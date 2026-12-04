import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from src.core.enums import HealthStatus

from src.ai.graph import build_risk_graph
from src.ai.tools.neo4j_db import Neo4jReadClient
from src.api.schemas import (
    CitationChunk,
    CompanySummary,
    ExecutionTelemetry,
    HealthResponse,
    RiskQueryRequest,
    RiskQueryResponse,
)
from src.core.config import Settings, get_settings
import openai

logger = logging.getLogger(__name__)


def _allowed_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "http://localhost:4200,http://127.0.0.1:4200")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(
    settings: Settings | None = None,
    neo4j_client: Neo4jReadClient | None = None,
    risk_graph: Any | None = None,
) -> FastAPI:
    """
    FastAPI application factory.
    In production, Neo4jReadClient and the compiled LangGraph are created inside lifespan.
    In tests, mocks can be injected directly to bypass live network connections.
    """
    # resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved_settings = settings or get_settings()
        owns_client = neo4j_client is None
        client = neo4j_client or Neo4jReadClient(
            uri=resolved_settings.neo4j_uri,
            user=resolved_settings.neo4j_read_user,
            password=resolved_settings.neo4j_read_password,
            database=resolved_settings.neo4j_database,
        )
        compiled_graph = risk_graph or build_risk_graph(client, resolved_settings)

        app.state.settings = resolved_settings
        app.state.neo4j = client
        app.state.risk_graph = compiled_graph
        logger.info("SEC 10-K GraphRAG API started successfully.")

        try:
            yield
        finally:
            if owns_client:
                client.close()
                logger.info("Closed Neo4jReadClient connection pool.")

    app = FastAPI(
        title="SEC 10-K Financial Risk GraphRAG API",
        version="1.0.0",
        description="Multi-Agent Hybrid Vector + BM25 + Neo4j Supply-Chain Risk Engine",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins(),
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_id_and_timing_middleware(request: Request, call_next: Any) -> Any:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()

        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        return response

    @app.get("/health", response_model=HealthResponse, tags=["Operations"])
    async def liveness_probe() -> HealthResponse:
        """Shallow liveness probe for Docker / Kubernetes."""
        return HealthResponse(status=HealthStatus.OK)

    @app.get("/ready", response_model=HealthResponse, tags=["Operations"])
    async def readiness_probe(request: Request) -> JSONResponse:
        """Deep readiness probe verifying live Neo4j connectivity."""
        client: Neo4jReadClient = request.app.state.neo4j
        try:
            await run_in_threadpool(client.run_read, "RETURN 1 AS ok", {})
            payload = HealthResponse(status=HealthStatus.READY, neo4j_connected=True)
            return JSONResponse(status_code=status.HTTP_200_OK, content=payload.model_dump())
        except Exception as exc:
            logger.error("Readiness check failed: %s", exc)
            payload = HealthResponse(status=HealthStatus.UNAVAILABLE, neo4j_connected=False)
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=payload.model_dump(),
            )

    @app.get("/api/v1/companies", response_model=list[CompanySummary], tags=["Metadata"])
    async def list_indexed_companies(request: Request) -> list[CompanySummary]:
        """List all indexed public companies available for risk scoping."""
        client: Neo4jReadClient = request.app.state.neo4j
        cypher = """
        MATCH (c:Company)
        WHERE c.ticker IS NOT NULL AND c.ticker <> ''
        RETURN c.ticker AS ticker,
            COALESCE(c.name, c.ticker) AS name,
            COALESCE(c.cik, '') AS cik
        ORDER BY c.ticker ASC
        LIMIT 100
        """
        try:
            rows = await run_in_threadpool(client.run_read, cypher, {})
            return [
                CompanySummary(
                    ticker=str(r["ticker"]),
                    name=str(r.get("name") or r["ticker"]),
                    cik=str(r.get("cik") or ""),
                )
                for r in rows
            ]
        except Exception as exc:
            logger.error("Failed to list companies: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Unable to retrieve companies from Neo4j.",
            ) from exc

    @app.post("/api/v1/risk/analyze", response_model=RiskQueryResponse, tags=["Risk Analysis"])
    async def analyze_risk(payload: RiskQueryRequest, request: Request) -> RiskQueryResponse:
        """Execute parallel Hybrid RRF + Neo4j Text2Cypher risk synthesis."""
        request_id: str = getattr(request.state, "request_id", str(uuid.uuid4()))
        graph = request.app.state.risk_graph
        start = time.perf_counter()


        try:
            result: dict[str, Any] = await run_in_threadpool(
                graph.invoke,
                {
                    "query": payload.query,
                    "tickers": payload.tickers,
                    "fiscal_year": payload.fiscal_year,
                },
            )
        except openai.RateLimitError as exc:
            logger.warning("Upstream OpenAI rate limit hit [request_id=%s]", request_id)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="LLM rate limit exceeded. Please retry shortly.",
                headers={"Retry-After": "10"},
            ) from exc
        except openai.APITimeoutError as exc:
            logger.error("Upstream OpenAI timeout [request_id=%s]", request_id)
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Upstream LLM provider timed out while generating the risk brief.",
            ) from exc
        except (openai.APIConnectionError, openai.APIStatusError) as exc:
            logger.error("Upstream OpenAI error [request_id=%s]: %s", request_id, exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Upstream LLM provider returned an error.",
            ) from exc
        except Exception as exc:
            logger.exception("Unhandled error during risk analysis [request_id=%s]", request_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Risk analysis pipeline failed unexpectedly.",
            ) from exc

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        raw_chunks = result.get("vector_chunks", [])
        graph_records = result.get("graph_records", [])

        return RiskQueryResponse(
            request_id=request_id,
            query=payload.query,
            tickers=payload.tickers,
            fiscal_year=payload.fiscal_year,
            synthesis=str(result.get("synthesis", "")),
            citations=[CitationChunk(**c) for c in raw_chunks],
            graph_records=graph_records,
            telemetry=ExecutionTelemetry(
                cypher_query=str(result.get("cypher_query", "")),
                cypher_error=result.get("cypher_error"),
                retry_count=int(result.get("retry_count", 0)),
                graph_degraded=bool(result.get("graph_degraded", False)),
                vector_chunk_count=len(raw_chunks),
                graph_record_count=len(graph_records),
                latency_ms=elapsed_ms,
            ),
        )

    return app

app = create_app()