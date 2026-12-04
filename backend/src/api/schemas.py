# backend/src/api/schemas.py
from typing import Any

from pydantic import BaseModel, Field, field_validator
from src.core.enums import HealthStatus, RetrievalSource


class RiskQueryRequest(BaseModel):
    """Validated payload for SEC 10-K multi-hop risk analysis."""

    query: str = Field(
        ...,
        min_length=5,
        max_length=1000,
        description="Natural-language financial or supply-chain risk question.",
        examples=["What is the second-order blast radius if ASML EUV shipments halt?"],
    )
    tickers: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Optional list of stock tickers to scope retrieval (e.g. ['NVDA', 'AAPL']).",
    )
    fiscal_year: int | None = Field(
        default=None,
        ge=2015,
        le=2030,
        description="Optional fiscal year filter (e.g. 2025).",
    )

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 5:
            raise ValueError("Query must contain at least 5 non-whitespace characters.")
        return cleaned

    @field_validator("tickers")
    @classmethod
    def normalize_tickers(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        for raw in values:
            ticker = raw.strip().upper()
            if not ticker:
                continue
            if not ticker.replace(".", "").replace("-", "").isalnum() or len(ticker) > 10:
                raise ValueError(f"Invalid ticker symbol: {raw!r}")
            if ticker not in seen:
                seen.add(ticker)
                normalized.append(ticker)
        return normalized


class CitationChunk(BaseModel):
    """Single 10-K filing excerpt returned by Hybrid Vector + BM25 RRF."""

    chunk_id: str
    ticker: str
    fiscal_year: int
    section: str
    text: str
    rrf_score: float
    sources: list[RetrievalSource]


class ExecutionTelemetry(BaseModel):
    """Observability metadata surfaced to the UI telemetry panel and logs."""

    cypher_query: str = ""
    cypher_error: str | None = None
    retry_count: int = 0
    graph_degraded: bool = False
    vector_chunk_count: int = 0
    graph_record_count: int = 0
    latency_ms: float = 0.0


class RiskQueryResponse(BaseModel):
    """Full structured response for POST /api/v1/risk/analyze."""

    request_id: str
    query: str
    tickers: list[str]
    fiscal_year: int | None
    synthesis: str
    citations: list[CitationChunk]
    graph_records: list[dict[str, Any]]
    telemetry: ExecutionTelemetry


class CompanySummary(BaseModel):
    """Indexed company metadata for UI ticker pickers."""

    ticker: str
    name: str
    cik: str


class HealthResponse(BaseModel):
    """Response contract for /health and /ready probes."""

    status: HealthStatus
    neo4j_connected: bool | None = None
    version: str = "1.0.0"