"""RAG Triad evaluation using 3 separate DeepEval GEval judges with steps and rubrics."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case import LLMTestCase, RetrievedContextData, SingleTurnParams


def build_graphrag_context(
    vector_chunks: Sequence[Mapping[str, Any]],
    graph_records: Sequence[Mapping[str, Any]],
) -> list[str | RetrievedContextData]:
    """Merge Branch A (10-K chunks) and Branch B (Neo4j records) for judge grounding."""
    contexts: list[str | RetrievedContextData] = [
        f"[{c.get('ticker', 'UNK')} - FY{c.get('fiscal_year', 'UNK')} {c.get('section', '')}] {c.get('text', '')}".strip()
        for c in vector_chunks
        if c.get("text")
    ]
    for record in graph_records:
        contexts.append(f"[NEO4J_GRAPH_RECORD] {json.dumps(dict(record), default=str)}")
    return contexts


def build_triad_metrics(
    model: str | Any = "gpt-4o-mini",
    context_threshold: float = 0.70,
    faithfulness_threshold: float = 0.85,
    relevancy_threshold: float = 0.80,
) -> tuple[GEval, GEval, GEval]:
    """Instantiate 3 separate GEval judges with fixed evaluation_steps and 0-10 Rubrics."""
    context_relevancy = GEval(
        name="Context Relevancy",
        model=model,
        threshold=context_threshold,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        evaluation_steps=[
            "Identify the specific companies, supply-chain links, and risk topics requested in 'input'.",
            "Evaluate what share of entries in 'retrieval context' contain facts or graph relationships directly useful for answering 'input'.",
            "Penalize generic SEC boilerplate or unrelated company chunks that add noise without helping answer 'input'.",
        ],
        rubric=[
            Rubric(score_range=(0, 2), expected_outcome="Retrieved context is mostly irrelevant or missing the target entities."),
            Rubric(score_range=(3, 6), expected_outcome="Retrieved context contains partial evidence mixed with substantial irrelevant boilerplate."),
            Rubric(score_range=(7, 9), expected_outcome="Most retrieved chunks and graph records directly support answering the query with minor noise."),
            Rubric(score_range=(10, 10), expected_outcome="Every retrieved item is focused, high-signal evidence directly targeting the query."),
        ],
    )

    faithfulness = GEval(
        name="Faithfulness",
        model=model,
        threshold=faithfulness_threshold,
        evaluation_params=[
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.RETRIEVAL_CONTEXT,
        ],
        evaluation_steps=[
            "Extract every factual, numerical, citation, and supply-chain claim made in 'actual output'.",
            "Verify that EVERY claim in 'actual output' is directly supported by either a 10-K/20-F chunk or a [NEO4J_GRAPH_RECORD] in 'retrieval context'.",
            "Heavily penalize any contradicted fact, fabricated citation, or unsupported pre-trained world knowledge not present in 'retrieval context'.",
        ],
        rubric=[
            Rubric(score_range=(0, 2), expected_outcome="Contains fabricated citations, contradicted facts, or major unsupported claims."),
            Rubric(score_range=(3, 6), expected_outcome="Core thesis is supported, but includes unverified external details or loose extrapolations."),
            Rubric(score_range=(7, 9), expected_outcome="All material claims are grounded in retrieval context with only trivial phrasing generalizations."),
            Rubric(score_range=(10, 10), expected_outcome="100% strictly grounded in retrieval context with accurate citations and zero outside assumptions."),
        ],
    )

    answer_relevancy = GEval(
        name="Answer Relevancy",
        model=model,
        threshold=relevancy_threshold,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        evaluation_steps=[
            "Identify every question, company, and comparison explicitly asked for in 'input'.",
            "Check whether 'actual output' directly and completely addresses each part of 'input'.",
            "Penalize evasive answers, missing requested companies, or off-topic tangents.",
        ],
        rubric=[
            Rubric(score_range=(0, 2), expected_outcome="Fails to address the user's question or discusses the wrong entities."),
            Rubric(score_range=(3, 6), expected_outcome="Partially answers the prompt but omits a requested company, hop, or comparison."),
            Rubric(score_range=(7, 9), expected_outcome="Directly answers all parts of the query with minor verbosity."),
            Rubric(score_range=(10, 10), expected_outcome="Concise, complete, and directly addresses every aspect of the analyst's question."),
        ],
    )

    return context_relevancy, faithfulness, answer_relevancy


def score_rag_triad(
    query: str,
    actual_output: str,
    vector_chunks: Sequence[Mapping[str, Any]],
    graph_records: Sequence[Mapping[str, Any]],
    model: str | Any = "gpt-4o-mini",
    metrics: tuple[GEval, GEval, GEval] | None = None,
) -> dict[str, Any]:
    """Run all 3 RAG Triad judges on one answerable GraphRAG execution."""
    retrieval_context = build_graphrag_context(vector_chunks, graph_records)
    if not retrieval_context:
        return {
            "context_relevancy": 0.0,
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "triad_passed": False,
            "reasons": {"skipped": "Empty retrieval_context; gate refusals deterministically instead."},
        }

    test_case = LLMTestCase(
        input=query,
        actual_output=actual_output,
        retrieval_context=retrieval_context,
    )

    ctx_metric, faith_metric, rel_metric = metrics or build_triad_metrics(model=model)
    for metric in (ctx_metric, faith_metric, rel_metric):
        metric.measure(test_case)

    ctx_score = round(float(ctx_metric.score or 0.0), 4)
    faith_score = round(float(faith_metric.score or 0.0), 4)
    rel_score = round(float(rel_metric.score or 0.0), 4)

    passed = bool(
        ctx_metric.is_successful()
        and faith_metric.is_successful()
        and rel_metric.is_successful()
    )

    return {
        "context_relevancy": ctx_score,
        "faithfulness": faith_score,
        "answer_relevancy": rel_score,
        "triad_passed": passed,
        "reasons": {
            "context_relevancy": ctx_metric.reason or "",
            "faithfulness": faith_metric.reason or "",
            "answer_relevancy": rel_metric.reason or "",
        },
    }


def summarize_triad(records: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:
    """Compute macro-averaged RAG Triad scores and pass rate across evaluated cases."""
    if not records:
        return {
            "evaluated_cases": 0,
            "avg_context_relevancy": 0.0,
            "avg_faithfulness": 0.0,
            "avg_answer_relevancy": 0.0,
            "triad_pass_rate": 0.0,
        }

    n = len(records)
    return {
        "evaluated_cases": n,
        "avg_context_relevancy": round(sum(float(r["context_relevancy"]) for r in records) / n, 4),
        "avg_faithfulness": round(sum(float(r["faithfulness"]) for r in records) / n, 4),
        "avg_answer_relevancy": round(sum(float(r["answer_relevancy"]) for r in records) / n, 4),
        "triad_pass_rate": round(sum(1 for r in records if r.get("triad_passed")) / n, 4),
    }