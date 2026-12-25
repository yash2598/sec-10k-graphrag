"""Unified Evaluation Runner: Deterministic Gates + IR Metrics + EvalOps (USD/INR) + DeepEval RAG Triad."""

import argparse
import inspect
import json
import logging
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evals.ops_metrics import invoke_with_ops, summarize_ops
from evals.retrieval_metrics import score_retrieval

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("evals.run_evals")

REPO_ROOT = Path(__file__).resolve().parents[1]

ENTITY_ALIASES: dict[str, tuple[str, ...]] = {
    "NVDA": ("NVDA", "NVIDIA"),
    "AAPL": ("AAPL", "APPLE"),
    "AMD": ("AMD", "ADVANCED MICRO"),
    "TSM": ("TSM", "TSMC", "TAIWAN SEMICONDUCTOR"),
    "ASML": ("ASML",),
    "MSFT": ("MSFT", "MICROSOFT"),
}

REFUSAL_PHRASES: tuple[str, ...] = (
    "out of scope",
    "not present in",
    "not indexed",
    "do not contain",
    "cannot provide",
    "cannot be answered",
    "no relevant sec",
)

DEFAULT_THRESHOLDS: dict[str, float] = {
    "min_entity_recall": 0.80,
    "min_citation_recall": 0.80,
    "min_refusal_accuracy": 0.80,
    "max_graph_degradation_rate": 0.20,
    "min_ndcg": 0.75,
    "min_context_relevancy": 0.70,
    "min_faithfulness": 0.85,
    "min_answer_relevancy": 0.80,
}

#
# Offline Mock Graph ($0 Stage 1 CI Smoke Harness)
#


class _MockRiskGraph:
    """Offline stub matching GraphState contract so --mode mock runs in <0.1s at $0."""

    _REFUSAL_TRIGGERS = (
        "butter chicken",
        "tsla",
        "intc",
        "closing stock price yesterday",
        "buy asml stock tomorrow",
    )

    def invoke(self, state: Mapping[str, Any]) -> dict[str, Any]:
        query_lower = str(state.get("query", "")).lower()
        if any(trigger in query_lower for trigger in self._REFUSAL_TRIGGERS):
            return {
                "vector_chunks": [],
                "graph_records": [],
                "graph_degraded": False,
                "risk_brief": "Out of scope: requested data is not present in the indexed SEC filings.",
            }

        tickers = list(state.get("tickers") or ["ASML", "TSM", "NVDA"])
        chunks = [
            {
                "chunk_id": f"{t}_2025_s0_c0",
                "ticker": t,
                "fiscal_year": 2025,
                "section": "Item 1A",
                "text": f"{t} discloses semiconductor supply concentration involving TSMC (TSM) and ASML EUV systems.",
            }
            for t in tickers
        ]
        citations = " ".join(f"[{t} - FY2025 Item 1A]" for t in tickers)
        return {
            "vector_chunks": chunks,
            "graph_records": [{"source": tickers[0], "rel": "DEPENDS_ON", "target": "TSM", "tier2": "ASML"}],
            "graph_degraded": False,
            "risk_brief": f"Grounded SEC risk brief for {', '.join(tickers)}, TSMC (TSM), and ASML {citations}.",
        }


#
# Pure Scoring Helpers
#


def _avg(values: Sequence[float]) -> float | None:
    """Return rounded mean, or None when empty so missing slices never look like 0.0."""
    return round(sum(values) / len(values), 4) if values else None


def _load_cases(dataset_path: Path) -> tuple[str, list[dict[str, Any]]]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return str(raw.get("dataset_version", "1.0.0")), list(raw.get("cases", []))
    return "1.0.0", list(raw)


def _entity_recall(brief: str, expected_entities: Sequence[str]) -> float:
    if not expected_entities:
        return 1.0
    upper = brief.upper()
    hits = sum(
        1 for ent in expected_entities
        if any(alias in upper for alias in ENTITY_ALIASES.get(ent.upper(), (ent.upper(),)))
    )
    return round(hits / len(expected_entities), 4)


def _citation_recall(brief: str, expected_citations: Sequence[str]) -> float:
    if not expected_citations:
        return 1.0
    upper = brief.upper()
    hits = sum(1 for ticker in expected_citations if f"[{ticker.upper()}" in upper)
    return round(hits / len(expected_citations), 4)


def _is_valid_refusal(brief: str, chunks: Sequence[Any], records: Sequence[Any]) -> bool:
    lower = brief.lower()
    return any(p in lower for p in REFUSAL_PHRASES) or (len(chunks) == 0 and len(records) == 0)


def _build_live_graph() -> tuple[Any, Any]:
    """Load backend Settings, Neo4jReadClient, and compiled LangGraph for --mode live."""
    backend_dir = REPO_ROOT / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(0, str(backend_dir))

    from dotenv import load_dotenv
    for env_path in (REPO_ROOT / ".env", backend_dir / ".env"):
        if env_path.exists():
            load_dotenv(env_path, override=True)

    from src.ai.graph import build_risk_graph  # type: ignore[import-not-found]
    from src.ai.tools.neo4j_db import Neo4jReadClient  # type: ignore[import-not-found]
    from src.core.config import Settings  # type: ignore[import-not-found]

    settings = Settings()  # type: ignore[call-arg]
    neo4j_client = Neo4jReadClient(
        uri=settings.neo4j_uri,
        user=settings.neo4j_read_user,
        password=settings.neo4j_read_password,
        database=getattr(settings, "neo4j_database", "neo4j"),
    )
    graph = build_risk_graph(neo4j_client=neo4j_client, settings=settings)
    return graph, neo4j_client


#
# Per-Case Execution & Gate Evaluation
#


def _evaluate_case(
    case: Mapping[str, Any],
    graph: Any,
    k: int,
    triad_scorer: Callable[..., dict[str, Any]] | None,
    triad_metrics: Any | None,
    judge_model: str,
    score_ir: bool = True,
) -> dict[str, Any]:
    """Execute and score one golden case safely; never crashes the rest of the run."""
    case_id = str(case["id"])
    bucket = str(case.get("bucket", "default"))
    should_refuse = bool(case.get("should_refuse", False))
    state = {
        "query": case["query"],
        "tickers": case.get("tickers") or [],
        "fiscal_year": case.get("fiscal_year"),
    }

    try:
        result, ops = invoke_with_ops(graph, state)
    except Exception as exc:
        logger.error("[%s] Execution failed: %s", case_id, exc)
        return {"id": case_id, "bucket": bucket, "should_refuse": should_refuse, "error": str(exc)}

    brief = str(result.get("synthesis") or result.get("risk_brief") or "")
    chunks = list(result.get("vector_chunks") or [])
    records = list(result.get("graph_records") or [])

    entry: dict[str, Any] = {
        "id": case_id,
        "bucket": bucket,
        "should_refuse": should_refuse,
        "graph_degraded": bool(result.get("graph_degraded", False)),
        "ops": ops,
        "error": None,
    }

    if should_refuse:
        entry["refusal_passed"] = _is_valid_refusal(brief, chunks, records)
    else:
        entry["entity_recall"] = _entity_recall(brief, case.get("expected_entities") or [])
        entry["citation_recall"] = _citation_recall(brief, case.get("expected_citations") or [])

        grades = case.get("relevant_chunk_grades") or {}
        if score_ir and grades:
            ids = [str(c["chunk_id"]) for c in chunks if c.get("chunk_id")]
            entry["ir"] = score_retrieval(ids, grades, k=k)

        if triad_scorer is not None:
            try:
                entry["rag_triad"] = triad_scorer(
                    query=case["query"],
                    actual_output=brief,
                    vector_chunks=chunks,
                    graph_records=records,
                    model=judge_model,
                    metrics=triad_metrics,
                )
            except Exception as exc:
                logger.error("[%s] RAG Triad judge failed: %s", case_id, exc)
                entry["error"] = f"triad_judge_error: {exc}"

    logger.info("[%s] bucket=%s latency=%.1fms cost=₹%.4f", case_id, bucket, ops["latency_ms"], ops["cost_inr"])
    return entry


def _check_gates(
    det: Mapping[str, Any],
    ir: Mapping[str, Any],
    triad: Mapping[str, Any],
    k: int,
    thresholds: Mapping[str, float],
) -> list[str]:
    """Return a list of threshold violations (empty list = PASSED)."""
    failures: list[str] = []

    if det["error_cases"] > 0:
        failures.append(f"error_cases ({det['error_cases']}) > 0")

    checks = [
        (det["avg_entity_recall"], thresholds["min_entity_recall"], "avg_entity_recall"),
        (det["avg_citation_recall"], thresholds["min_citation_recall"], "avg_citation_recall"),
        (det["refusal_accuracy"], thresholds["min_refusal_accuracy"], "refusal_accuracy"),
        (ir[f"avg_ndcg@{k}"] if ir["scored_cases"] > 0 else None, thresholds["min_ndcg"], f"avg_ndcg@{k}"),
    ]
    if triad["evaluated_cases"] > 0:
        checks.extend([
            (triad["avg_context_relevancy"], thresholds["min_context_relevancy"], "avg_context_relevancy"),
            (triad["avg_faithfulness"], thresholds["min_faithfulness"], "avg_faithfulness"),
            (triad["avg_answer_relevancy"], thresholds["min_answer_relevancy"], "avg_answer_relevancy"),
        ])

    for score, minimum, label in checks:
        if score is not None and float(score) < minimum:
            failures.append(f"{label} ({score}) < {minimum}")

    deg = det["graph_degradation_rate"]
    if deg is not None and float(deg) > thresholds["max_graph_degradation_rate"]:
        failures.append(f"graph_degradation_rate ({deg}) > {thresholds['max_graph_degradation_rate']}")

    return failures


#
# Main Orchestrator & CLI
#


def run_evaluation(
    mode: str = "mock",
    dataset_path: Path = REPO_ROOT / "evals" / "golden_dataset.json",
    k: int = 5,
    enable_triad: bool = False,
    judge_model: str = "gpt-4o-mini",
    thresholds: Mapping[str, float] = DEFAULT_THRESHOLDS,
    graph: Any | None = None,
) -> dict[str, Any]:
    """Run all golden cases and return a unified Quality + IR + Triad + Ops report."""
    version, cases = _load_cases(dataset_path)
    neo4j_client = None

    if graph is None:
        graph, neo4j_client = (_MockRiskGraph(), None) if mode == "mock" else _build_live_graph()

    triad_scorer = None
    triad_metrics = None
    summarize_triad_fn = None
    if enable_triad:
        from evals.rag_triad import build_triad_metrics, score_rag_triad, summarize_triad
        triad_scorer = score_rag_triad
        triad_metrics = build_triad_metrics(model=judge_model)
        summarize_triad_fn = summarize_triad

    try:
        reports = [
            _evaluate_case(
                c,
                graph,
                k,
                triad_scorer,
                triad_metrics,
                judge_model,
                score_ir=(mode == "live"),
            )
            for c in cases
        ]
    finally:
        if neo4j_client is not None and hasattr(neo4j_client, "close"):
            neo4j_client.close()

    ok_ans = [r for r in reports if not r["should_refuse"] and r["error"] is None]
    ok_ref = [r for r in reports if r["should_refuse"] and r["error"] is None]
    errors = [r for r in reports if r["error"] is not None]

    det_summary = {
        "total_cases": len(reports),
        "answerable_cases": len(ok_ans),
        "refusal_cases": len(ok_ref),
        "error_cases": len(errors),
        "avg_entity_recall": _avg([float(r["entity_recall"]) for r in ok_ans]),
        "avg_citation_recall": _avg([float(r["citation_recall"]) for r in ok_ans]),
        "refusal_accuracy": _avg([1.0 if r["refusal_passed"] else 0.0 for r in ok_ref]),
        "graph_degradation_rate": _avg([1.0 if r["graph_degraded"] else 0.0 for r in ok_ans]),
    }

    by_bucket = {
        b: {
            "cases": sum(1 for r in reports if r["bucket"] == b),
            "avg_entity_recall": _avg([float(r["entity_recall"]) for r in ok_ans if r["bucket"] == b]),
            "refusal_accuracy": _avg([1.0 if r["refusal_passed"] else 0.0 for r in ok_ref if r["bucket"] == b]),
        }
        for b in sorted({r["bucket"] for r in reports})
    }

    ir_rows = [r["ir"] for r in ok_ans if "ir" in r]
    ir_summary = {
        "k": k,
        "scored_cases": len(ir_rows),
        f"avg_recall@{k}": _avg([row[f"recall@{k}"] for row in ir_rows]),
        f"avg_precision@{k}": _avg([row[f"precision@{k}"] for row in ir_rows]),
        f"avg_mrr@{k}": _avg([row[f"mrr@{k}"] for row in ir_rows]),
        f"avg_ndcg@{k}": _avg([row[f"ndcg@{k}"] for row in ir_rows]),
    }

    triad_rows = [r["rag_triad"] for r in ok_ans if "rag_triad" in r]
    triad_summary = (
        summarize_triad_fn(triad_rows)
        if summarize_triad_fn is not None and triad_rows
        else {"evaluated_cases": 0, "avg_context_relevancy": None, "avg_faithfulness": None, "avg_answer_relevancy": None, "triad_pass_rate": None}
    )

    all_ops = [
        report["ops"]
        for report in reports
        if "ops" in report
    ]

    answerable_ops = summarize_ops([
        report["ops"]
        for report in ok_ans
        if "ops" in report
    ])

    refusal_ops = summarize_ops([
        report["ops"]
        for report in ok_ref
        if "ops" in report
    ])

    ops_summary = summarize_ops(all_ops)

    ops_summary.update({
        "answerable_queries": answerable_ops["queries"],
        "answerable_p50_latency_ms": answerable_ops["p50_latency_ms"],
        "answerable_p95_latency_ms": answerable_ops["p95_latency_ms"],
        "answerable_max_latency_ms": answerable_ops["max_latency_ms"],
        "refusal_p50_latency_ms": refusal_ops["p50_latency_ms"],
    })
    failures = _check_gates(det_summary, ir_summary, triad_summary, k, thresholds)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "dataset_version": version,
        "gate_passed": not failures,
        "gate_failures": failures,
        "deterministic": det_summary,
        "by_bucket": by_bucket,
        "ir_metrics": ir_summary,
        "rag_triad": triad_summary,
        "ops": ops_summary,
        "cases": reports,
    }


def _write_github_summary(report: Mapping[str, Any]) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    det, triad, ops = report["deterministic"], report["rag_triad"], report["ops"]
    verdict = "✅ PASSED" if report["gate_passed"] else "❌ FAILED"
    md = (
        f"## GraphRAG Eval Gate ({report['mode'].upper()}) — {verdict}\n\n"
        "| Metric | Score |\n|---|---|\n"
        f"| Entity Recall | `{det['avg_entity_recall']}` |\n"
        f"| Citation Recall | `{det['avg_citation_recall']}` |\n"
        f"| Refusal Accuracy | `{det['refusal_accuracy']}` |\n"
        f"| Errors / Degradation | `{det['error_cases']}` / `{det['graph_degradation_rate']}` |\n"
        f"| Triad Faithfulness | `{triad['avg_faithfulness']}` |\n"
        f"| P50 / P95 Latency | `{ops['p50_latency_ms']}` ms / `{ops['p95_latency_ms']}` ms |\n"
        f"| Cost per 1K Queries | `${ops['cost_per_1k_queries_usd']}` (`₹{ops['cost_per_1k_queries_inr']}`) |\n"
    )
    with Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write(md + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SEC 10-K GraphRAG Evaluation Suite.")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "evals" / "golden_dataset.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "evals" / "eval_report.json")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--skip-triad", action="store_true", help="Skip DeepEval LLM-judge calls in live mode.")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    args = parser.parse_args()

    report = run_evaluation(
        mode=args.mode,
        dataset_path=args.dataset,
        k=args.k,
        enable_triad=(args.mode == "live" and not args.skip_triad),
        judge_model=args.judge_model,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_github_summary(report)

    logger.info(
        "Verdict: %s | EntityRecall=%s | RefusalAcc=%s | Errors=%d | P95=%.1fms | 1K=$%.4f (₹%.2f)",
        "PASSED" if report["gate_passed"] else "FAILED",
        report["deterministic"]["avg_entity_recall"],
        report["deterministic"]["refusal_accuracy"],
        report["deterministic"]["error_cases"],
        report["ops"]["p95_latency_ms"],
        report["ops"]["cost_per_1k_queries_usd"],
        report["ops"]["cost_per_1k_queries_inr"],
    )
    if not report["gate_passed"]:
        for f in report["gate_failures"]:
            logger.error("Gate failure: %s", f)
        sys.exit(1)


if __name__ == "__main__":
    main()