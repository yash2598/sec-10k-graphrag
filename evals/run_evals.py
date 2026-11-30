# evals/run_evals.py
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# Ensure `backend/src` is importable when invoked from repo root
_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from evals.metrics import (
    HybridRiskJudge,
    JudgeScores,
    check_quality_gates,
    compute_citation_accuracy,
    compute_entity_recall,
)


def load_golden_dataset(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_mock_case(case: dict[str, Any]) -> dict[str, Any]:
    """Deterministic mock execution for zero-cost CI pipeline validation."""
    citations = " ".join(f"[{t} - FY{case['fiscal_year']} Item 1A]" for t in case["expected_citations"])
    synthesis = f"{case['reference_answer']} {citations}"
    return {
        "synthesis": synthesis,
        "hybrid_context": f"Mock grounded context for {case['id']}",
        "graph_degraded": False,
        "retry_count": 0,
        "latency_ms": 12.5,
        "judge": JudgeScores(
            faithfulness=1.0,
            answer_relevancy=0.95,
            multi_hop_completeness=0.95,
            rationale="Mock evaluation mode.",
        ),
    }


def _run_live_case(
    case: dict[str, Any],
    graph: Any,
    judge: HybridRiskJudge,
) -> dict[str, Any]:
    from src.ai.agents.synthesizer import format_graph_context, format_vector_context

    start = time.perf_counter()
    res: dict[str, Any] = graph.invoke(
        {
            "query": case["query"],
            "tickers": case["tickers"],
            "fiscal_year": case["fiscal_year"],
        }
    )
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    vector_ctx = format_vector_context(res.get("vector_chunks", []))
    graph_ctx = format_graph_context(
        res.get("graph_records", []),
        bool(res.get("graph_degraded", False)),
    )
    hybrid_context = f"### 10-K Chunks\n{vector_ctx}\n\n### Graph Records\n{graph_ctx}"
    synthesis = str(res.get("synthesis", ""))

    scores = judge.score(
        query=case["query"],
        reference_answer=case["reference_answer"],
        hybrid_context=hybrid_context,
        synthesis=synthesis,
    )
    return {
        "synthesis": synthesis,
        "hybrid_context": hybrid_context,
        "graph_degraded": bool(res.get("graph_degraded", False)),
        "retry_count": int(res.get("retry_count", 0)),
        "latency_ms": latency_ms,
        "judge": scores,
    }


def run_evaluation(
    dataset_path: Path,
    output_path: Path,
    mode: str = "mock",
) -> tuple[dict[str, Any], list[str]]:
    cases = load_golden_dataset(dataset_path)
    results: list[dict[str, Any]] = []

    neo4j_client = None
    graph = None
    judge = None

    if mode == "live":
        from langchain_openai import ChatOpenAI
        from src.ai.graph import build_risk_graph
        from src.ai.tools.neo4j_db import Neo4jReadClient
        from src.core.config import get_settings

        settings = get_settings()
        neo4j_client = Neo4jReadClient(
            uri=settings.neo4j_uri,
            user=settings.neo4j_read_user,
            password=settings.neo4j_read_password,
            database=settings.neo4j_database,
        )
        graph = build_risk_graph(neo4j_client, settings)
        judge_llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0.0,
            api_key=settings.openai_api_key,  # type: ignore[arg-type]
        )
        judge = HybridRiskJudge(judge_llm)

    try:
        for case in cases:
            if mode == "live":
                assert graph is not None and judge is not None
                outcome = _run_live_case(case, graph, judge)
            else:
                outcome = _run_mock_case(case)

            scores: JudgeScores = outcome["judge"]
            entity_recall = compute_entity_recall(outcome["synthesis"], case["expected_entities"])
            citation_acc = compute_citation_accuracy(outcome["synthesis"], case["expected_citations"])

            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "faithfulness": scores.faithfulness,
                    "answer_relevancy": scores.answer_relevancy,
                    "multi_hop_completeness": scores.multi_hop_completeness,
                    "entity_recall": entity_recall,
                    "citation_accuracy": citation_acc,
                    "graph_degraded": outcome["graph_degraded"],
                    "retry_count": outcome["retry_count"],
                    "latency_ms": outcome["latency_ms"],
                    "rationale": scores.rationale,
                }
            )
    finally:
        if neo4j_client is not None:
            neo4j_client.close()

    count = max(1, len(results))
    summary = {
        "mode": mode,
        "total_cases": len(results),
        "avg_faithfulness": round(sum(r["faithfulness"] for r in results) / count, 4),
        "avg_answer_relevancy": round(sum(r["answer_relevancy"] for r in results) / count, 4),
        "avg_multi_hop_completeness": round(sum(r["multi_hop_completeness"] for r in results) / count, 4),
        "avg_entity_recall": round(sum(r["entity_recall"] for r in results) / count, 4),
        "avg_citation_accuracy": round(sum(r["citation_accuracy"] for r in results) / count, 4),
        "graph_degradation_rate": round(sum(1 for r in results if r["graph_degraded"]) / count, 4),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in results) / count, 2),
        "cases": results,
    }

    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    failures = check_quality_gates(summary)
    return summary, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SEC 10-K GraphRAG Evaluation Suite")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--dataset", type=Path, default=_REPO_ROOT / "evals" / "golden_dataset.json")
    parser.add_argument("--output", type=Path, default=_REPO_ROOT / "evals" / "eval_report.json")
    args = parser.parse_args()

    summary, failures = run_evaluation(args.dataset, args.output, mode=args.mode)

    print("\n=== SEC 10-K GraphRAG Evaluation Summary ===")
    print(f"Mode:                  {summary['mode']}")
    print(f"Cases Evaluated:       {summary['total_cases']}")
    print(f"Avg Faithfulness:      {summary['avg_faithfulness']:.2%}")
    print(f"Avg Answer Relevancy:  {summary['avg_answer_relevancy']:.2%}")
    print(f"Avg Multi-Hop Score:   {summary['avg_multi_hop_completeness']:.2%}")
    print(f"Avg Entity Recall:     {summary['avg_entity_recall']:.2%}")
    print(f"Avg Citation Accuracy: {summary['avg_citation_accuracy']:.2%}")
    print(f"Graph Degraded Rate:   {summary['graph_degradation_rate']:.2%}")
    print(f"Avg Latency (ms):      {summary['avg_latency_ms']}")
    print(f"Report saved to:       {args.output}\n")

    if failures:
        print("QUALITY GATES FAILED:")
        for msg in failures:
            print(f"  - {msg}")
        sys.exit(1)

    print("ALL QUALITY GATES PASSED.")


if __name__ == "__main__":
    main()