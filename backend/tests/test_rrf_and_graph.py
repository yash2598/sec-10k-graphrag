from typing import Any
from src.ai.state import RetrievedChunk
from src.ai.tools.vector_db import HybridRetriever


class _ReverseReranker:
    """Deterministic fake reranker that promotes the last RRF candidate to Rank #1."""

    def __init__(self) -> None:
        self.received_count = 0

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        self.received_count = len(chunks)
        return list(reversed(chunks))[:top_k]


class _CrashingReranker:
    def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        raise RuntimeError("ONNX runtime failure")


def test_hybrid_retriever_applies_reranker_to_widened_rrf_pool() -> None:
    fake_hits = [
        {"chunk_id": f"c{i}", "ticker": "NVDA", "fiscal_year": 2025, "section": "Item 1A", "text": f"Chunk {i}"}
        for i in range(6)
    ]

    class _StubNeo4j:
        def run_read(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            return fake_hits if "vector.queryNodes" in cypher else []

    class _StubEmbeddings:
        def embed_query(self, text: str) -> list[float]:
            return [0.1] * 4

    reranker = _ReverseReranker()
    retriever = HybridRetriever(
        neo4j_client=_StubNeo4j(),  # type: ignore[arg-type]
        embeddings=_StubEmbeddings(),  # type: ignore[arg-type]
        reranker=reranker,
        rerank_candidates=6,
    )
    results = retriever.search("ASML EUV risk", top_k=2)
    assert reranker.received_count == 6
    assert [r["chunk_id"] for r in results] == ["c5", "c4"]


def test_hybrid_retriever_falls_back_to_rrf_when_reranker_fails() -> None:
    fake_hits = [
        {"chunk_id": "c0", "ticker": "NVDA", "fiscal_year": 2025, "section": "Item 1A", "text": "Top RRF"},
        {"chunk_id": "c1", "ticker": "NVDA", "fiscal_year": 2025, "section": "Item 1A", "text": "Second RRF"},
    ]

    class _StubNeo4j:
        def run_read(self, cypher: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
            return fake_hits if "vector.queryNodes" in cypher else []

    class _StubEmbeddings:
        def embed_query(self, text: str) -> list[float]:
            return [0.1] * 4

    retriever = HybridRetriever(
        neo4j_client=_StubNeo4j(),  # type: ignore[arg-type]
        embeddings=_StubEmbeddings(),  # type: ignore[arg-type]
        reranker=_CrashingReranker(),
        rerank_candidates=5,
    )
    results = retriever.search("ASML EUV risk", top_k=1)
    assert [r["chunk_id"] for r in results] == ["c0"]

def test_multi_ticker_retrieval_recovers_missing_issuer() -> None:
    nvda_hits = [
        {
            "chunk_id": "nvda_1",
            "ticker": "NVDA",
            "fiscal_year": 2025,
            "section": "Item 1A",
            "text": "NVIDIA supply chain risk",
            "score": 0.95,
        },
        {
            "chunk_id": "nvda_2",
            "ticker": "NVDA",
            "fiscal_year": 2025,
            "section": "Item 1A",
            "text": "NVIDIA manufacturing risk",
            "score": 0.90,
        },
    ]

    amd_hits = [
        {
            "chunk_id": "amd_1",
            "ticker": "AMD",
            "fiscal_year": 2025,
            "section": "Item 1A",
            "text": "AMD wafer supply risk",
            "score": 0.85,
        },
    ]

    class _StubNeo4j:
        def run_read(
            self,
            cypher: str,
            params: dict[str, Any] | None = None,
        ) -> list[dict[str, Any]]:

            if "vector.queryNodes" in cypher:
                return nvda_hits

            if "vector.similarity.cosine" in cypher:
                assert params is not None
                assert params["tickers"] == ["AMD"]
                return amd_hits

            return []

    class _StubEmbeddings:
        def embed_query(self, text: str) -> list[float]:
            return [0.1] * 4

    retriever = HybridRetriever(
        neo4j_client=_StubNeo4j(),  # type: ignore[arg-type]
        embeddings=_StubEmbeddings(),  # type: ignore[arg-type]
    )

    results = retriever.search(
        query="shared semiconductor supply chain risks",
        tickers=["NVDA", "AMD"],
        fiscal_year=2025,
        top_k=2,
    )

    assert len(results) == 2
    assert {chunk["ticker"] for chunk in results} == {"NVDA", "AMD"}