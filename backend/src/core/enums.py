from enum import StrEnum


class ForbiddenCypherKeyword(StrEnum):
    """Cypher write, schema-mutation, and privileged operations blocked in read-only mode."""

    CREATE = "CREATE"
    MERGE = "MERGE"
    DELETE = "DELETE"
    DETACH = "DETACH"
    SET = "SET"
    REMOVE = "REMOVE"
    DROP = "DROP"
    LOAD_CSV = "LOAD CSV"
    FOREACH = "FOREACH"
    APOC = "APOC"
    DBMS = "DBMS"


class AllowedNeo4jProcedure(StrEnum):
    """Strict allowlist of Neo4j CALL procedures permitted by Neo4jReadClient."""

    VECTOR_QUERY_NODES = "db.index.vector.queryNodes"
    FULLTEXT_QUERY_NODES = "db.index.fulltext.queryNodes"


class RetrievalSource(StrEnum):
    """Hybrid search branch provenance tags attached to RRF-ranked chunks."""

    VECTOR = "vector"
    BM25 = "bm25"


class HealthStatus(StrEnum):
    """Standardized status values for /health and /ready probes."""

    OK = "ok"
    READY = "ready"
    UNAVAILABLE = "unavailable"


class GraphNode(StrEnum):
    """LangGraph node identifiers for the parallel diamond workflow."""

    SCOPE_GUARD = "scope_guard"
    VECTOR_RETRIEVER = "vector_retriever"
    GRAPH_TRAVERSER = "graph_traverser"
    SYNTHESIZER = "synthesizer"