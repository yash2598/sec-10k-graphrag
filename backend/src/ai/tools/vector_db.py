import logging
import re
import tempfile
from typing import Any, Protocol
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from langchain_openai import OpenAIEmbeddings
from time import perf_counter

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

def select_with_ticker_coverage(
    ranked: list[RetrievedChunk],
    candidates: list[RetrievedChunk],
    tickers: list[str],
    top_k: int,
) -> list[RetrievedChunk]:
    """Preserve issuer coverage without losing the ranking of other results."""
    if not tickers:
        return ranked[:top_k]

    ordered = ranked + candidates
    best_by_ticker: dict[str, RetrievedChunk] = {}

    for chunk in ordered:
        best_by_ticker.setdefault(chunk["ticker"].upper(), chunk)

    selected: list[RetrievedChunk] = []
    selected_ids: set[str] = set()

    # Reserve one result per requested ticker when evidence is available.
    for ticker in tickers[:top_k]:
        chunk = best_by_ticker.get(ticker)
        if chunk and chunk["chunk_id"] not in selected_ids:
            selected.append(chunk)
            selected_ids.add(chunk["chunk_id"])

    # Fill remaining positions according to ranking.
    for chunk in ordered:
        if len(selected) >= top_k:
            break

        if chunk["chunk_id"] not in selected_ids:
            selected.append(chunk)
            selected_ids.add(chunk["chunk_id"])

    return selected[:top_k]


class ChunkReranker(Protocol):
    """Protocol for Stage-2 cross-encoder rerankers (enables offline unit testing)."""

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]: ...


class FlashRankReranker:
    """Lightweight ONNX CPU cross-encoder reranker via FlashRank"""

    def __init__(
        self,
        model_name: str = "ms-marco-TinyBERT-L-2-v2",
        cache_dir: str | None = None,
    ) -> None:
        from flashrank import Ranker  # Lazy import so tests/disabled mode skip ONNX load

        resolved_cache = cache_dir or str(Path(tempfile.gettempdir()) / "flashrank_cache")
        self._ranker = Ranker(model_name=model_name, cache_dir=resolved_cache)
        logger.info("Initialized FlashRankReranker (model=%s, cache=%s)", model_name, resolved_cache)

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if len(chunks) <= 1:
            return chunks[:top_k]

        from flashrank import RerankRequest

        passages = [
            {"id": idx, "text": f"[{c['ticker']}] {c['section']}] {c['text']}"}
            for idx, c in enumerate(chunks)
        ]
        ranked = self._ranker.rerank(RerankRequest(query=query, passages=passages))
        reordered = [chunks[int(item["id"])] for item in ranked[:top_k]]
        return reordered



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
        vector_index_fetch_k: int = 50,
        vector_candidate_limit: int = 20,
        bm25_candidate_limit: int = 20,
        min_vector_score: float | None = None,
        reranker: ChunkReranker | None = None,
        rerank_candidates: int = 12,
    ) -> None:
        self._neo4j = neo4j_client
        self._embeddings = embeddings
        self._vector_index = vector_index
        self._fulltext_index = fulltext_index
        self._rrf_k = rrf_k
        self._vector_index_fetch_k = vector_index_fetch_k
        self._vector_candidate_limit = vector_candidate_limit
        self._bm25_candidate_limit = bm25_candidate_limit
        self._min_vector_score = min_vector_score
        self._reranker = reranker
        self._rerank_candidates = rerank_candidates
        

    def search(
        self,
        query: str,
        tickers: list[str] | None = None,
        fiscal_year: int | None = None,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        normalized_tickers = list(dict.fromkeys(
            ticker.strip().upper()
            for ticker in (tickers or [])
            if ticker and ticker.strip()
        ))

        rerank_pool_size = max(top_k, self._rerank_candidates)

        embedding_started = perf_counter()
        query_embedding = self._embeddings.embed_query(query)

        logger.info(
            "LATENCY stage=query_embedding duration_ms=%.2f",
            (perf_counter() - embedding_started) * 1000,
        )

        retrieval_started = perf_counter()
        # Vector and BM25 retrieval run concurrently.
        with ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="hybrid-retrieval",
        ) as executor:

            vector_future = executor.submit(
                self._run_vector_search,
                embedding=query_embedding,
                tickers=normalized_tickers,
                fiscal_year=fiscal_year,
                index_fetch_k=self._vector_index_fetch_k,
                candidate_limit=self._vector_candidate_limit,
            )

            bm25_future = executor.submit(
                self._run_bm25_search,
                query=query,
                tickers=normalized_tickers,
                fiscal_year=fiscal_year,
                candidate_limit=self._bm25_candidate_limit,
            )

            vector_hits = vector_future.result()
            bm25_hits = bm25_future.result()

        logger.info(
            "LATENCY stage=vector_bm25_parallel duration_ms=%.2f "
            "vector_hits=%d bm25_hits=%d",
            (perf_counter() - retrieval_started) * 1000,
            len(vector_hits),
            len(bm25_hits),
        )

        # Identify requested issuers missing from BOTH retrieval paths.
        available_tickers = {
            str(hit["ticker"]).upper()
            for hit in vector_hits + bm25_hits
            if hit.get("ticker")
        }

        missing_tickers = [
            ticker
            for ticker in normalized_tickers
            if ticker not in available_tickers
        ]

        # Exact cosine fallback runs only for missing issuers.
        if missing_tickers:
            fallback_started = perf_counter()
            logger.info(
                "No retrieval candidates for tickers %s; "
                "running scoped cosine fallback.",
                missing_tickers,
            )

            fallback_hits = self._run_scoped_exact_vector_search(
                embedding=query_embedding,
                tickers=missing_tickers,
                fiscal_year=fiscal_year,
                limit=self._vector_candidate_limit,
            )

            vector_hits.extend(fallback_hits)
            logger.info(
                "LATENCY stage=exact_vector_fallback duration_ms=%.2f "
                "missing_tickers=%d fallback_hits=%d",
                (perf_counter() - fallback_started) * 1000,
                len(missing_tickers),
                len(fallback_hits),
            )

            # Keep the combined vector candidates globally score-ordered.
            vector_hits.sort(
                key=lambda hit: float(hit["score"]),
                reverse=True,
            )

        if self._min_vector_score is not None:
            vector_hits = [
                hit
                for hit in vector_hits
                if float(hit["score"]) >= self._min_vector_score
            ]

        # Keep the complete fused candidate pool for coverage selection.
        fused = reciprocal_rank_fusion(
            vector_hits=vector_hits,
            bm25_hits=bm25_hits,
            rrf_k=self._rrf_k,
            top_k=len(vector_hits) + len(bm25_hits),
        )

        ranked = fused[:top_k]

        if self._reranker and len(fused) > 1:
            rerank_started = perf_counter()
            try:
                ranked = self._reranker.rerank(
                    query=query,
                    chunks=fused[:rerank_pool_size],
                    top_k=top_k,
                )

            except Exception:
                logger.exception(
                    "Cross-encoder reranking failed; "
                    "falling back to RRF ordering."
                )
            logger.info(
                "LATENCY stage=reranking duration_ms=%.2f candidates=%d",
                (perf_counter() - rerank_started) * 1000,
                min(len(fused), rerank_pool_size),
            )

        return select_with_ticker_coverage(
            ranked=ranked,
            candidates=fused,
            tickers=normalized_tickers,
            top_k=top_k,
        )

    def _run_vector_search(
        self,
        embedding: list[float],
        tickers: list[str],
        fiscal_year: int | None,
        index_fetch_k: int,
        candidate_limit: int,
    ) -> list[dict[str, Any]]:

        cypher = """
        CALL db.index.vector.queryNodes(
            $index_name,
            $index_fetch_k,
            $embedding
        )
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
        LIMIT $candidate_limit
        """

        return self._neo4j.run_read(
            cypher,
            {
                "index_name": self._vector_index,
                "index_fetch_k": index_fetch_k,
                "embedding": embedding,
                "tickers": tickers,
                "fiscal_year": fiscal_year,
                "candidate_limit": candidate_limit,
            },
        )

    def _run_scoped_exact_vector_search(
        self,
        embedding: list[float],
        tickers: list[str],
        fiscal_year: int | None,
        limit: int,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top cosine-similar chunks independently for each
        missing ticker. Prevents one issuer from consuming the limit.
        """
        cypher = """
        UNWIND $tickers AS ticker

        MATCH (node:Chunk)
        WHERE node.ticker = ticker
          AND ($fiscal_year IS NULL OR node.fiscal_year = $fiscal_year)
          AND node.embedding IS NOT NULL

        WITH ticker, node,
             vector.similarity.cosine(node.embedding, $embedding) AS score
        WHERE score IS NOT NULL

        ORDER BY ticker, score DESC

        WITH ticker, collect({
            chunk_id: node.chunk_id,
            ticker: node.ticker,
            fiscal_year: node.fiscal_year,
            section: node.section,
            text: node.text,
            score: score
        })[0..$limit] AS ticker_hits

        UNWIND ticker_hits AS hit

        RETURN hit.chunk_id AS chunk_id,
               hit.ticker AS ticker,
               hit.fiscal_year AS fiscal_year,
               hit.section AS section,
               hit.text AS text,
               hit.score AS score

        ORDER BY score DESC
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
        candidate_limit: int,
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
        LIMIT $candidate_limit
        """

        try:
            return self._neo4j.run_read(
                cypher,
                {
                    "index_name": self._fulltext_index,
                    "q": escaped,
                    "tickers": tickers,
                    "fiscal_year": fiscal_year,
                    "candidate_limit": candidate_limit,
                },
            )

        except Exception:
            logger.exception(
                "BM25 retrieval failed; continuing with vector results."
            )
            return []