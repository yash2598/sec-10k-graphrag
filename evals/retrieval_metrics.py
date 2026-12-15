"""Minimal, deterministic IR retrieval metrics: Recall@K, Precision@K, MRR@K, NDCG@K."""

import math
from collections.abc import Mapping, Sequence


def _top_k_unique(retrieved_ids: Sequence[str], k: int) -> list[str]:
    """Return up to k unique retrieved IDs while preserving rank order."""
    return list(dict.fromkeys(retrieved_ids))[: max(0, k)]


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 5) -> float:
    """Fraction of all relevant chunks found in the top-k results."""
    if k <= 0 or not relevant_ids:
        return 0.0
    hits = sum(1 for cid in _top_k_unique(retrieved_ids, k) if cid in relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 5) -> float:
    """Standard TREC Precision@K: relevant chunks in top-k divided by k."""
    if k <= 0 or not relevant_ids:
        return 0.0
    hits = sum(1 for cid in _top_k_unique(retrieved_ids, k) if cid in relevant_ids)
    return hits / k


def mrr_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int = 5) -> float:
    """Reciprocal rank (1 / rank) of the first relevant chunk within top-k."""
    if k <= 0 or not relevant_ids:
        return 0.0
    for rank, cid in enumerate(_top_k_unique(retrieved_ids, k), start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevance_grades: Mapping[str, int | float],
    k: int = 5,
) -> float:
    """Normalized Discounted Cumulative Gain @ K using exponential gain."""
    if k <= 0 or not relevance_grades:
        return 0.0

    ideal = sorted((float(g) for g in relevance_grades.values() if g > 0), reverse=True)[:k]
    idcg = sum((2.0**rel - 1.0) / math.log2(i + 2) for i, rel in enumerate(ideal))
    if idcg == 0.0:
        return 0.0

    dcg = sum(
        (2.0 ** float(relevance_grades[cid]) - 1.0) / math.log2(i + 2)
        for i, cid in enumerate(_top_k_unique(retrieved_ids, k))
        if relevance_grades.get(cid, 0) > 0
    )
    return dcg / idcg


def score_retrieval(
    retrieved_ids: Sequence[str],
    relevance_grades: Mapping[str, int | float],
    k: int = 5,
    min_grade: int = 2,
) -> dict[str, float]:
    """Compute all 4 IR metrics for one query in a single flat dictionary."""
    relevant = {cid for cid, g in relevance_grades.items() if g >= min_grade}
    return {
        f"recall@{k}": round(recall_at_k(retrieved_ids, relevant, k), 4),
        f"precision@{k}": round(precision_at_k(retrieved_ids, relevant, k), 4),
        f"mrr@{k}": round(mrr_at_k(retrieved_ids, relevant, k), 4),
        f"ndcg@{k}": round(ndcg_at_k(retrieved_ids, relevance_grades, k), 4),
    }