
"""Deterministic, bounded Neo4j traversal for SEC supplier-risk analysis."""

from __future__ import annotations

import logging
import re
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class ReadOnlyGraphClient(Protocol):
    """Minimal interface required from the read-only Neo4j client."""

    def run_read(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...


# Current ingestion uses DEPENDS_ON and HAS_RISK.
# Legacy relationship names are retained for compatibility with older DBs.
GRAPH_TRAVERSAL_CYPHER = """
    MATCH (company:Company)
    WHERE company.ticker IN $tickers

    OPTIONAL MATCH path =
        (company)-[:DEPENDS_ON|SUPPLIED_BY*1..2]->(supplier:Supplier)
    WHERE $fiscal_year IS NULL
    OR all(edge IN relationships(path) WHERE edge.fiscal_year = $fiscal_year)

    WITH company,
        collect(
            DISTINCT CASE
                WHEN path IS NULL THEN null
                ELSE {
                    entities: [
                        node IN nodes(path)
                        | coalesce(node.ticker, node.name, node.cik, 'Unknown')
                    ],
                    edges: [
                        edge IN relationships(path)
                        | {
                            type: type(edge),
                            fiscal_year: edge.fiscal_year,
                            dependency_type: coalesce(
                                edge.dependency_type,
                                edge.section
                            ),
                            criticality: edge.criticality,
                            evidence: substring(
                                coalesce(edge.evidence, edge.summary, ''),
                                0,
                                400
                            )
                        }
                    ]
                }
            END
        )[0..12] AS dependency_paths

    OPTIONAL MATCH
        (company)-[risk_edge:HAS_RISK|EXPOSED_TO]->(risk:RiskFactor)
    WHERE $fiscal_year IS NULL
    OR coalesce(risk.fiscal_year, risk_edge.fiscal_year) = $fiscal_year

    RETURN
        company.ticker AS ticker,
        company.name AS company,
        dependency_paths,
        collect(
            DISTINCT CASE
                WHEN risk IS NULL THEN null
                ELSE {
                    category: risk.category,
                    severity: coalesce(risk.severity, risk_edge.severity),
                    summary: coalesce(risk.summary, risk_edge.summary),
                    fiscal_year: coalesce(
                        risk.fiscal_year,
                        risk_edge.fiscal_year
                    )
                }
            END
        )[0..8] AS risk_factors
    ORDER BY ticker
    LIMIT 10
    """.strip()


_COMPANY_ALIASES: dict[str, tuple[str, ...]] = {
    "NVDA": ("NVDA", "NVIDIA"),
    "AAPL": ("AAPL", "APPLE"),
    "AMD": ("AMD", "ADVANCED MICRO DEVICES"),
    "TSM": ("TSM", "TSMC", "TAIWAN SEMICONDUCTOR"),
    "ASML": ("ASML", "ASML HOLDING"),
    "MSFT": ("MSFT", "MICROSOFT"),
}


def _infer_tickers(query: str) -> list[str]:
    """Resolve known issuers mentioned in a query."""
    normalized = query.upper()

    matches = [
        ticker
        for ticker, aliases in _COMPANY_ALIASES.items()
        if any(
            re.search(rf"\b{re.escape(alias)}\b", normalized)
            for alias in aliases
        )
    ]

    return sorted(matches)


class GraphTraverserAgent:
    """Execute one fixed, parameterized, read-only graph query."""

    def __init__(self, neo4j_client: ReadOnlyGraphClient) -> None:
        self._neo4j = neo4j_client

    @staticmethod
    def _degraded_result(
        cypher: str,
        exc: Exception,
    ) -> dict[str, Any]:
        logger.exception("Deterministic graph traversal failed.")

        return {
            "cypher_query": cypher,
            "cypher_error": (
                f"Graph traversal failed: {type(exc).__name__}"
            ),
            "retry_count": 0,
            "graph_records": [],
            "graph_degraded": True,
        }

    def run(
        self,
        query: str,
        tickers: list[str] | None = None,
        fiscal_year: int | None = None,
    ) -> dict[str, Any]:

        normalized_tickers = sorted(
            {
                ticker.strip().upper()
                for ticker in (tickers or [])
                if ticker and ticker.strip()
            }
        )

        # Infer known companies only when the request has no explicit scope.
        if not normalized_tickers:
            normalized_tickers = _infer_tickers(query)

        # Never run a graph-wide traversal without a known issuer scope.
        if not normalized_tickers:
            return {
                "cypher_query": "",
                "cypher_error": None,
                "retry_count": 0,
                "graph_records": [],
                "graph_degraded": False,
            }

        params: dict[str, Any] = {
            "tickers": normalized_tickers,
            "fiscal_year": fiscal_year,
        }

        try:
            records = self._neo4j.run_read(
                GRAPH_TRAVERSAL_CYPHER,
                params,
            )

            useful_records = [
                record
                for record in records
                if record.get("dependency_paths")
                or record.get("risk_factors")
            ]

            return {
                "cypher_query": GRAPH_TRAVERSAL_CYPHER,
                "cypher_error": None,
                "retry_count": 0,
                "graph_records": useful_records,
                "graph_degraded": False,
            }

        except Exception as exc:
            return self._degraded_result(
                GRAPH_TRAVERSAL_CYPHER,
                exc,
            )
