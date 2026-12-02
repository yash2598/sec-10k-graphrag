from typing import Any
import httpx
import openai
from fastapi.testclient import TestClient

from src.core.config import Settings
from src.main import create_app


def _test_settings() -> Settings:
    return Settings(
        neo4j_uri="bolt://localhost:7687",
        neo4j_read_user="neo4j",
        neo4j_read_password="password",
        openai_api_key="sk-test",
    )


class _StubNeo4j:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def run_read(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if self.fail:
            raise RuntimeError("Neo4j unreachable")
        if "MATCH (c:Company)" in cypher:
            return [{"ticker": "NVDA", "name": "NVIDIA Corporation", "cik": "0001045810"}]
        return [{"ok": 1}]

    def close(self) -> None:
        pass


class _StubGraph:
    def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            "synthesis": "First-Order: TSMC. Second-Order: ASML [NVDA - FY2025 Item 1A].",
            "vector_chunks": [
                {
                    "chunk_id": "nvda_2025_0",
                    "ticker": "NVDA",
                    "fiscal_year": 2025,
                    "section": "Item 1A",
                    "text": "NVIDIA relies on TSMC for wafer fabrication.",
                    "rrf_score": 0.032787,
                    "sources": ["vector", "bm25"],
                }
            ],
            "graph_records": [{"company": "NVDA", "supplier": "TSMC"}],
            "cypher_query": "MATCH (c:Company)-[:SUPPLIED_BY]->(s) RETURN c.ticker, s.name LIMIT 25",
            "cypher_error": None,
            "retry_count": 0,
            "graph_degraded": False,
        }


def test_health_and_ready_endpoints() -> None:
    app = create_app(
        settings=_test_settings(),
        neo4j_client=_StubNeo4j(fail=False),  # type: ignore[arg-type]
        risk_graph=_StubGraph(),
    )
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert "X-Request-ID" in health.headers

        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["neo4j_connected"] is True


def test_ready_returns_503_when_neo4j_down() -> None:
    app = create_app(
        settings=_test_settings(),
        neo4j_client=_StubNeo4j(fail=True),  # type: ignore[arg-type]
        risk_graph=_StubGraph(),
    )
    with TestClient(app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert ready.json()["neo4j_connected"] is False


def test_analyze_risk_normalizes_tickers_and_returns_telemetry() -> None:
    app = create_app(
        settings=_test_settings(),
        neo4j_client=_StubNeo4j(),  # type: ignore[arg-type]
        risk_graph=_StubGraph(),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/risk/analyze",
            json={
                "query": "What is NVIDIA's foundry risk?",
                "tickers": [" nvda ", "NVDA", "tsm"],
                "fiscal_year": 2025,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["tickers"] == ["NVDA", "TSM"]
        assert body["telemetry"]["graph_degraded"] is False
        assert body["telemetry"]["vector_chunk_count"] == 1
        assert body["citations"][0]["ticker"] == "NVDA"


def test_analyze_risk_rejects_invalid_payload() -> None:
    app = create_app(
        settings=_test_settings(),
        neo4j_client=_StubNeo4j(),  # type: ignore[arg-type]
        risk_graph=_StubGraph(),
    )
    with TestClient(app) as client:
        resp = client.post("/api/v1/risk/analyze", json={"query": "hi", "tickers": ["NVDA"]})
        assert resp.status_code == 422


def test_list_companies_endpoint() -> None:
    app = create_app(
        settings=_test_settings(),
        neo4j_client=_StubNeo4j(),  # type: ignore[arg-type]
        risk_graph=_StubGraph(),
    )
    with TestClient(app) as client:
        resp = client.get("/api/v1/companies")
        assert resp.status_code == 200
        assert resp.json()[0]["ticker"] == "NVDA"

class _ErrorGraph:
    """Stub graph that raises a specific upstream exception on invoke."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
        raise self._exc


def _dummy_openai_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def test_analyze_risk_returns_429_on_openai_rate_limit() -> None:
    req = _dummy_openai_request()
    exc = openai.RateLimitError(
        message="Rate limit exceeded",
        response=httpx.Response(429, request=req),
        body=None,
    )
    app = create_app(
        settings=_test_settings(),
        neo4j_client=_StubNeo4j(),  # type: ignore[arg-type]
        risk_graph=_ErrorGraph(exc),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/risk/analyze",
            json={"query": "What is NVIDIA's foundry risk?", "tickers": ["NVDA"]},
        )
        assert resp.status_code == 429
        assert resp.headers.get("Retry-After") == "10"
        assert "rate limit" in resp.json()["detail"].lower()


def test_analyze_risk_returns_504_on_openai_timeout() -> None:
    exc = openai.APITimeoutError(request=_dummy_openai_request())
    app = create_app(
        settings=_test_settings(),
        neo4j_client=_StubNeo4j(),  # type: ignore[arg-type]
        risk_graph=_ErrorGraph(exc),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/risk/analyze",
            json={"query": "What is NVIDIA's foundry risk?", "tickers": ["NVDA"]},
        )
        assert resp.status_code == 504
        assert "timed out" in resp.json()["detail"].lower()


def test_analyze_risk_returns_502_on_openai_connection_error() -> None:
    exc = openai.APIConnectionError(
        message="Upstream socket reset",
        request=_dummy_openai_request(),
    )
    app = create_app(
        settings=_test_settings(),
        neo4j_client=_StubNeo4j(),  # type: ignore[arg-type]
        risk_graph=_ErrorGraph(exc),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/risk/analyze",
            json={"query": "What is NVIDIA's foundry risk?", "tickers": ["NVDA"]},
        )
        assert resp.status_code == 502
        assert "upstream llm provider" in resp.json()["detail"].lower()