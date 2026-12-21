
from pathlib import Path

from evals.metrics import (
    check_quality_gates,
    compute_citation_accuracy,
    compute_entity_recall,
)
from evals.run_evals import run_evaluation


def test_deterministic_entity_and_citation_metrics() -> None:
    text = "First-order risk is TSMC; second-order risk is ASML [NVDA - FY2025 Item 1A]."

    assert compute_entity_recall(text, ["TSMC", "ASML", "AMD"]) == round(2 / 3, 4)
    assert compute_citation_accuracy(text, ["NVDA", "AMD"]) == 0.5


def test_quality_gates_detect_regressions() -> None:
    bad_summary = {
        "avg_faithfulness": 0.70,
        "avg_entity_recall": 0.65,
        "graph_degradation_rate": 0.50,
    }
    failures = check_quality_gates(bad_summary)
    assert len(failures) == 3

    good_summary = {
        "avg_faithfulness": 0.92,
        "avg_entity_recall": 0.90,
        "graph_degradation_rate": 0.0,
    }
    assert check_quality_gates(good_summary) == []



def test_mock_evaluation_runner_generates_report() -> None:
    dataset = Path(__file__).resolve().parents[1] / "golden_dataset.json"

    report = run_evaluation(
        mode="mock",
        dataset_path=dataset,
    )

    assert report["deterministic"]["total_cases"] == 20
    assert report["deterministic"]["error_cases"] == 0
    assert report["mode"] == "mock"
    assert report["gate_failures"] == []
    assert report["gate_passed"] is True
