
from typing import Any

from src.ai.agents.traverser import (
    GRAPH_TRAVERSAL_CYPHER,
    GraphTraverserAgent,
)


class _StubNeo4j:
    def __init__(
        self,
        rows: list[dict[str, Any]] | None = None,
        fail: bool = False,
    ) -> None:
        self.rows = rows or []
        self.fail = fail
        self.calls: list[
            tuple[str, dict[str, Any] | None]
        ] = []

    def run_read(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        self.calls.append((cypher, params))

        if self.fail:
            raise RuntimeError("database unavailable")

        return self.rows


def test_graph_traverser_uses_parameterized_two_hop_query() -> None:
    expected_record = {
        "ticker": "NVDA",
        "company": "NVIDIA Corporation",
        "dependency_paths": [
            {"entities": ["NVDA", "TSM", "ASML"], "edges": []}
        ],
        "risk_factors": [],
    }

    client = _StubNeo4j(rows=[expected_record])
    agent = GraphTraverserAgent(client)

    result = agent.run(
        query="Trace NVIDIA exposure through TSMC to ASML.",
        tickers=[" nvda ", "TSM", "NVDA"],
        fiscal_year=2025,
    )

    assert len(client.calls) == 1

    cypher, params = client.calls[0]

    assert cypher == GRAPH_TRAVERSAL_CYPHER
    assert params == {
        "tickers": ["NVDA", "TSM"],
        "fiscal_year": 2025,
    }
    assert "DEPENDS_ON|SUPPLIED_BY*1..2" in cypher
    assert "HAS_RISK|EXPOSED_TO" in cypher
    assert result["graph_records"] == [expected_record]
    assert result["graph_degraded"] is False
    assert result["retry_count"] == 0


def test_graph_traverser_infers_known_tickers() -> None:
    client = _StubNeo4j(
        rows=[
            {
                "ticker": "AAPL",
                "dependency_paths": [
                    {"entities": ["AAPL", "TSM"]}
                ],
                "risk_factors": [],
            }
        ]
    )

    result = GraphTraverserAgent(client).run(
        "Trace Apple exposure to ASML through TSMC."
    )

    assert client.calls[0][1] == {
        "tickers": ["AAPL", "ASML", "TSM"],
        "fiscal_year": None,
    }
    assert result["graph_degraded"] is False


def test_graph_traverser_skips_query_without_known_ticker() -> None:
    client = _StubNeo4j()

    result = GraphTraverserAgent(client).run(
        "Which filings disclose advanced packaging bottlenecks?"
    )

    assert client.calls == []
    assert result["graph_records"] == []
    assert result["graph_degraded"] is False
    assert result["cypher_query"] == ""


def test_graph_traverser_degrades_without_retry_on_database_failure() -> None:
    client = _StubNeo4j(fail=True)

    result = GraphTraverserAgent(client).run(
        "What risks does NVIDIA disclose?",
        tickers=["NVDA"],
    )

    assert len(client.calls) == 1
    assert result["graph_records"] == []
    assert result["graph_degraded"] is True
    assert result["retry_count"] == 0
    assert result["cypher_error"] == (
        "Graph traversal failed: RuntimeError"
    )


def test_graph_traverser_drops_empty_company_rows() -> None:
    client = _StubNeo4j(
        rows=[
            {
                "ticker": "AAPL",
                "dependency_paths": [],
                "risk_factors": [],
            },
            {
                "ticker": "NVDA",
                "dependency_paths": [
                    {"entities": ["NVDA", "TSM"]}
                ],
                "risk_factors": [],
            },
        ]
    )

    result = GraphTraverserAgent(client).run(
        "What about NVDA?",
        tickers=["NVDA", "AAPL"],
    )

    assert [row["ticker"] for row in result["graph_records"]] == [
        "NVDA"
    ]
