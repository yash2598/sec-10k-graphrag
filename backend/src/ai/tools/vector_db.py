import logging
import re
from typing import Any

from langchain_openai import OpenAIEmbeddings

from src.ai.state import RetrievedChunk
from src.ai.tools.neo4j_db import Neo4jReadClient
from src.core.enums import RetrievalSource

logger = logging.getLogger(__name__)

# Lucene special characters that can trigger syntax errors in Neo4j fulltext queries
_LUCENE_SPECIAL_RE = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\\/])')


def escape_lucence_query(raw_query: str) -> str:
    """Escape Lucene operators so user punctuation never breaks BM25 full-text search."""
    cleaned = _LUCENE_SPECIAL_RE.sub(r"\\\1", raw_query).strip()
    return cleaned or "risk"


def reciprocal_rank_fusion(
    vector_hits: list[dict[str, Any]],
    bm25_hits: list[dict[str, Any]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """
    Fuse ranked dense-vector hits and sparse BM25 hits using Reciprocal Rank Fusion:
        RRF_score(d) = sum( 1 / (rrf_k + rank_i(d)) )
    Rank-based fusion avoids normalizing incompatible cosine (0..1) and BM25 (0..inf) scales.
    """
    fused: dict[str, dict[str, Any]] = {}

    def _accumulate(hits: list[dict[str, Any]], source_label: str) -> None:
        for rank, item in enumerate(hits, start=1):
            cid = item["chunk_id"]
            if cid not in fused:
                fused[cid] = {
                    "chunk_id": cid,
                    "ticker": item["ticker"],
                    "fiscal_year": int(item["fiscal_year"]),
                    "section": item["section"],
                    "text": item["text"],
                    "rrf_score": 0.0,
                    "sources": [],
                }
            fused[cid]["rrf_score"] += 1.0 / (rrf_k + rank)
            if source_label not in fused[cid]["sources"]:
                fused[cid]["sources"].append(source_label)

    _accumulate(vector_hits, RetrievalSource.VECTOR)
    _accumulate(bm25_hits, RetrievalSource.BM25)

    ranked = sorted(fused.values(), key=lambda row: row["rrf_score"], reverse=True)
    return [
        RetrievedChunk(
            chunk_id=r["chunk_id"],
            ticker=r["ticker"],
            fiscal_year=r["fiscal_year"],
            section=r["section"],
            text=r["text"],
            rrf_score=round(r["rrf_score"], 6),
            sources=r["sources"],
        )
        for r in ranked[:top_k]
    ]


class HybridRetriever:
    """
    Runs Neo4j native HNSW Vector Search + Lucene BM25 Full-Text Search
    and fuses results via Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        neo4j_client: Neo4jReadClient,
        embeddings: OpenAIEmbeddings,
        vector_index: str = "sec_10k_chunks",
        fulltext_index: str = "sec_10k_ft",
        rrf_k: int = 60,
    ) -> None:
        self._neo4j = neo4j_client
        self._embeddings = embeddings
        self._vector_index = vector_index
        self._fulltext_index = fulltext_index
        self._rrf_k = rrf_k

    def search(
        self,
        query: str,
        tickers: list[str] | None = None,
        fiscal_year: int | None = None,
        top_k: int = 5,
        fetch_k: int = 50,
    ) -> list[RetrievedChunk]:
        normalized_tickers = [t.upper() for t in (tickers or []) if t.strip()]
        # Dynamic oversampling: widen candidate pool when filtering to specific tickers
        effective_fetch_k = max(fetch_k, top_k * 10 * max(1, len(normalized_tickers)))

        query_embedding = self._embeddings.embed_query(query)
        vector_hits = self._run_vector_search(
            query_embedding, normalized_tickers, fiscal_year, effective_fetch_k
        )
        bm25_hits = self._run_bm25_search(
            query, normalized_tickers, fiscal_year, effective_fetch_k
        )

        # Anti-starvation fallback: if global ANN + ticker post-filter returned 0 hits,
        # run exact cosine scoring scoped directly to the requested tickers' chunks.
        if not vector_hits and normalized_tickers:
            logger.info(
                "HNSW post-filter returned 0 hits for %s; falling back to ticker-scoped exact cosine.",
                normalized_tickers,
            )
            vector_hits = self._run_scoped_exact_vector_search(
                query_embedding, normalized_tickers, fiscal_year, top_k * 2
            )

        return reciprocal_rank_fusion(
            vector_hits=vector_hits,
            bm25_hits=bm25_hits,
            rrf_k=self._rrf_k,
            top_k=top_k,
        )

    def _run_vector_search(
        self,
        embedding: list[float],
        tickers: list[str],
        fiscal_year: int | None,
        fetch_k: int,
    ) -> list[dict[str, Any]]:
        cypher = """
        CALL db.index.vector.queryNodes($index_name, $fetch_k, $embedding)
        YIELD node, score
        WHERE (size($tickers) = 0 OR node.ticker IN $tickers)
          AND ($fiscal_year IS NULL OR node.fiscal_year = $fiscal_year)
        RETURN node.chunk_id AS chunk_id,
               node.ticker AS ticker,
               node.fiscal_year AS fiscal_year,
               node.section AS section,
               node.text AS text,
               score
        ORDER BY score DESC
        LIMIT 25
        """
        return self._neo4j.run_read(
            cypher,
            {
                "index_name": self._vector_index,
                "fetch_k": fetch_k,
                "embedding": embedding,
                "tickers": tickers,
                "fiscal_year": fiscal_year,
            },
        )

    def _run_scoped_exact_vector_search(
        self,
        embedding: list[float],
        tickers: list[str],
        fiscal_year: int | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        cypher = """
        MATCH (node:Chunk)
        WHERE node.ticker IN $tickers
          AND ($fiscal_year IS NULL OR node.fiscal_year = $fiscal_year)
          AND node.embedding IS NOT NULL
        WITH node, vector.similarity.cosine(node.embedding, $embedding) AS score
        RETURN node.chunk_id AS chunk_id,
               node.ticker AS ticker,
               node.fiscal_year AS fiscal_year,
               node.section AS section,
               node.text AS text,
               score
        ORDER BY score DESC
        LIMIT $limit
        """
        return self._neo4j.run_read(
            cypher,
            {
                "tickers": tickers,
                "fiscal_year": fiscal_year,
                "embedding": embedding,
                "limit": limit,
            },
        )

    def _run_bm25_search(
        self,
        query: str,
        tickers: list[str],
        fiscal_year: int | None,
        fetch_k: int,
    ) -> list[dict[str, Any]]:
        escaped = escape_lucence_query(query)
        cypher = """
        CALL db.index.fulltext.queryNodes($index_name, $q)
        YIELD node, score
        WHERE (size($tickers) = 0 OR node.ticker IN $tickers)
          AND ($fiscal_year IS NULL OR node.fiscal_year = $fiscal_year)
        RETURN node.chunk_id AS chunk_id,
               node.ticker AS ticker,
               node.fiscal_year AS fiscal_year,
               node.section AS section,
               node.text AS text,
               score
        ORDER BY score DESC
        LIMIT $fetch_k
        """
        try:
            return self._neo4j.run_read(
                cypher,
                {
                    "index_name": self._fulltext_index,
                    "q": escaped,
                    "tickers": tickers,
                    "fiscal_year": fiscal_year,
                    "fetch_k": min(fetch_k, 50),
                },
            )
        except Exception as exc:
            logger.warning("BM25 fulltext query failed (continuing with vector hits): %s", exc)
            return []