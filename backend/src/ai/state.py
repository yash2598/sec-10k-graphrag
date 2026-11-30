from typing import Any, Required, TypedDict


class RetrievedChunk(TypedDict):
    """Normalized 10-K text chunk returned by Hybrid Vector + BM25 RRF retrieval."""

    chunk_id: str
    ticker: str
    fiscal_year: int
    section: str
    text: str
    rrf_score: float
    sources: list[str]  # e.g. ["vector", "bm25"]


class GraphState(TypedDict, total=False):
    """Shared state passed across the parallel LangGraph StateGraph."""

    # Inputs (required at invocation)
    query: Required[str]
    tickers: list[str]
    fiscal_year: int | None

    # Vector + BM25 branch outputs
    vector_chunks: list[RetrievedChunk]

    # Graph Traversal branch outputs & telemetry
    cypher_query: str
    cypher_error: str | None
    retry_count: int
    graph_records: list[dict[str, Any]]
    graph_degraded: bool

    # Final Synthesizer output
    synthesis: str
