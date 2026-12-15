# evals/ops_metrics.py
"""Minimal EvalOps metrics: P50/P95 latency, token accounting, and USD + INR unit economics."""

import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback

logger = logging.getLogger(__name__)

DEFAULT_USD_TO_INR = float(os.getenv("USD_TO_INR") or "92.15")

# USD per 1,000,000 tokens: (input_usd, output_usd, cached_input_usd)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-4o-mini": (0.15, 0.60, 0.075),
    "gpt-4o": (2.50, 10.00, 1.25),
    "gpt-4.1-mini": (0.40, 1.60, 0.10),
    "gpt-5-nano": (0.05, 0.40, 0.025),
    "gpt-6-luna": (0.10, 0.50, 0.05),
    "text-embedding-3-small": (0.02, 0.0, 0.02),
    "text-embedding-3-large": (0.13, 0.0, 0.13),
}


def _match_pricing(model_name: str) -> tuple[float, float, float]:
    """Match exact or dated snapshot model names (e.g., 'gpt-4o-mini-2024-07-18')."""
    lower = model_name.lower()
    for prefix in sorted(MODEL_PRICING_PER_1M, key=len, reverse=True):
        if lower.startswith(prefix):
            return MODEL_PRICING_PER_1M[prefix]
    logger.warning("Unknown model '%s' in pricing table; defaulting to gpt-4o-mini rates.", model_name)
    return MODEL_PRICING_PER_1M["gpt-4o-mini"]


def percentile(values: Sequence[float], p: float) -> float:
    """Compute linear-interpolated percentile (clamped to 0..100) using stdlib only."""
    if not values:
        return 0.0
    clamped_p = min(100.0, max(0.0, float(p)))
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (clamped_p / 100.0)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (idx - lo) * (ordered[hi] - ordered[lo])


def calculate_usage_cost(
    usage_by_model: Mapping[str, Mapping[str, Any]],
    query_text: str = "",
    embedding_model: str = "text-embedding-3-small",
    usd_to_inr: float = DEFAULT_USD_TO_INR,
) -> dict[str, float | int]:
    """Convert LangChain usage_metadata + query embedding into tokens, USD, and INR."""
    input_tokens = 0
    output_tokens = 0
    cost_usd = 0.0

    for model_name, usage in usage_by_model.items():
        in_tok = int(usage.get("input_tokens", 0))
        out_tok = int(usage.get("output_tokens", 0))
        details = usage.get("input_token_details") or {}
        cached_tok = min(in_tok, int(details.get("cache_read", 0)))

        in_rate, out_rate, cache_rate = _match_pricing(model_name)
        cost_usd += ((in_tok - cached_tok) * in_rate + cached_tok * cache_rate + out_tok * out_rate) / 1_000_000

        input_tokens += in_tok
        output_tokens += out_tok

    if query_text.strip():
        embed_tokens = max(1, len(query_text) // 4)
        emb_rate, _, _ = _match_pricing(embedding_model)
        cost_usd += (embed_tokens * emb_rate) / 1_000_000

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "cost_usd": round(cost_usd, 8),
        "cost_inr": round(cost_usd * usd_to_inr, 6),
    }


def invoke_with_ops(
    graph: Any,
    state: Mapping[str, Any],
    embedding_model: str = "text-embedding-3-small",
    usd_to_inr: float = DEFAULT_USD_TO_INR,
) -> tuple[dict[str, Any], dict[str, float | int]]:
    """Run one LangGraph invocation while capturing wall-clock latency, USD, and INR."""
    start = time.perf_counter()
    with get_usage_metadata_callback() as cb:
        result = graph.invoke(state)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    ops = calculate_usage_cost(
        cb.usage_metadata,
        query_text=str(state.get("query", "")),
        embedding_model=embedding_model,
        usd_to_inr=usd_to_inr,
    )
    ops["latency_ms"] = latency_ms
    return result, ops


def summarize_ops(
    records: Sequence[Mapping[str, float | int]],
    usd_to_inr: float = DEFAULT_USD_TO_INR,
) -> dict[str, float | int]:
    """Aggregate per-query ops dicts into P50/P95 latency and USD/INR per-1K metrics."""
    if not records:
        return {
            "queries": 0,
            "p50_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "max_latency_ms": 0.0,
            "avg_input_tokens": 0.0,
            "avg_output_tokens": 0.0,
            "total_cost_usd": 0.0,
            "total_cost_inr": 0.0,
            "cost_per_1k_queries_usd": 0.0,
            "cost_per_1k_queries_inr": 0.0,
        }

    n = len(records)
    latencies = [float(r["latency_ms"]) for r in records]
    total_usd = sum(float(r["cost_usd"]) for r in records)
    per_1k_usd = (total_usd / n) * 1000.0

    return {
        "queries": n,
        "p50_latency_ms": round(percentile(latencies, 50), 2),
        "p95_latency_ms": round(percentile(latencies, 95), 2),
        "max_latency_ms": round(max(latencies), 2),
        "avg_input_tokens": round(sum(int(r["input_tokens"]) for r in records) / n, 1),
        "avg_output_tokens": round(sum(int(r["output_tokens"]) for r in records) / n, 1),
        "total_cost_usd": round(total_usd, 6),
        "total_cost_inr": round(total_usd * usd_to_inr, 4),
        "cost_per_1k_queries_usd": round(per_1k_usd, 4),
        "cost_per_1k_queries_inr": round(per_1k_usd * usd_to_inr, 2),
    }