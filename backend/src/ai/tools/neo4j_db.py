import logging
import re
from typing import Any, LiteralString, cast
from neo4j import GraphDatabase, Query, RoutingControl
from src.core.enums import AllowedNeo4jProcedure, ForbiddenCypherKeyword
from time import perf_counter

logger = logging.getLogger(__name__)

_FORBIDDEN_PATTERN = "|".join(
    re.escape(kw.value).replace(r"\ ", r"\s+")
    for kw in ForbiddenCypherKeyword
)
FORBIDDEN_KEYWORDS = re.compile(rf"\b({_FORBIDDEN_PATTERN})\b", re.IGNORECASE)

ALLOWED_PROCEDURES: frozenset[str] = frozenset(AllowedNeo4jProcedure)

CALL_PROC_PATTERN = re.compile(r"\bCALL\s+([a-zA-Z0-9_.]+)", re.IGNORECASE)
CALL_SUBQUERY_PATTERN = re.compile(r"\bCALL\s*\{", re.IGNORECASE)
BOUNDED_HOP_PATTERN = re.compile(r"\*(\d*)\.\.(\d*)")
UNBOUNDED_HOP_PATTERN = re.compile(r"\[\s*[^\]]*\*+(?!\d+\.\.\d+)")


class CypherSecurityError(ValueError):
    """Raised when a Cypher query violates read-only or traversal-depth policies."""


def sanitize_cypher(cypher: str, max_hops: int = 3) -> LiteralString:
    """
    Validate LLM-generated or parameterized Cypher before database execution.
    Enforces four guardrails:
        1. Strips comments to prevent keyword smuggling.
        2. Blocks mutating/privileged keywords.
        3. Restricts CALL statements strictly to allowlisted read-only index procedures.
        4. Caps variable-length path traversals to *1..max_hops to prevent graph DoS.
    """
    if not cypher or not cypher.strip():
        raise CypherSecurityError("Empty Cypher query is not allowed.")

    # Step 1: Strip /* block */ and // line comments before inspecting keywords
    cleaned = re.sub(r"/\*.*?\*/|//[^\n]*", " ", cypher, flags=re.DOTALL).strip()

    # Step 2: Reject any write or privileged operation
    if match := FORBIDDEN_KEYWORDS.search(cleaned):
        raise CypherSecurityError(f"Blocked forbidden Cypher keyword: {match.group(0)}")

    # Step 3: Block CALL { ... } subqueries and allowlist named procedures only
    if CALL_SUBQUERY_PATTERN.search(cleaned):
        raise CypherSecurityError("CALL { ... } subqueries are not permitted.")

    for proc in CALL_PROC_PATTERN.findall(cleaned):
        if proc not in ALLOWED_PROCEDURES:
            raise CypherSecurityError(f"Procedure call not allowlisted: {proc}")

    # Step 4: Block unbounded (*) or overly deep (*1..10) traversals
    if UNBOUNDED_HOP_PATTERN.search(cleaned):
        raise CypherSecurityError("Unbounded variable-length traversal (*) blocked.")

    for _, end in BOUNDED_HOP_PATTERN.findall(cleaned):
        if not end or int(end) > max_hops:
            raise CypherSecurityError(
                f"Traversal depth exceeds maximum bound (*1..{max_hops})."
            )

    return cast(LiteralString, cleaned)


class Neo4jReadClient:
    """
    Synchronous, thread-safe, read-only Neo4j client.
    Designed to run inside FastAPI/Starlette worker threads and LangGraph ThreadPoolExecutor
    without blocking the asyncio event loop.
    """

    def __init__(
        self,
        uri: str,
        user: str,
        password: str,
        database: str = "neo4j",
        max_pool_size: int = 100,
        timeout_s: float = 5.0,
    ) -> None:
        self._database = database
        self._timeout_s = timeout_s
        self._driver = GraphDatabase.driver(
            uri,
            auth=(user, password),
            max_connection_pool_size=max_pool_size,
        )
        logger.info("Initialized Neo4jReadClient (pool=%d, timeout=%.1fs)", max_pool_size, timeout_s)

    def verify_connectivity(self) -> None:
        """Fail-fast health check used during FastAPI lifespan startup and /health."""
        self._driver.verify_connectivity()

    
    def run_read(
        self,
        cypher: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Validate and execute a read-only, parameterized Cypher query."""
        safe_cypher = sanitize_cypher(cypher)
        normalized_query = safe_cypher.lower()

        if "db.index.vector.querynodes" in normalized_query:
            query_kind = "vector_index"
        elif "db.index.fulltext.querynodes" in normalized_query:
            query_kind = "bm25_index"
        elif "vector.similarity.cosine" in normalized_query:
            query_kind = "exact_vector_fallback"
        elif "depends_on" in normalized_query or "supplied_by" in normalized_query:
            query_kind = "graph_traversal"
        else:
            query_kind = "read_query"

        started = perf_counter()

        try:
            records, _, _ = self._driver.execute_query(
                Query(safe_cypher, timeout=self._timeout_s),
                parameters_=params or {},
                database_=self._database,
                routing_=RoutingControl.READ,
            )

            results = [record.data() for record in records]

            logger.info(
                "LATENCY stage=neo4j_%s duration_ms=%.2f records=%d",
                query_kind,
                (perf_counter() - started) * 1000,
                len(results),
            )

            return results

        except Exception:
            logger.exception(
                "Neo4j %s failed after %.2f ms",
                query_kind,
                (perf_counter() - started) * 1000,
            )
            raise


    def close(self) -> None:
        """Gracefully close pooled sockets on container shutdown."""
        self._driver.close()
        logger.info("Closed Neo4j driver connection pool.")