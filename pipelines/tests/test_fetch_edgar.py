# pipelines/tests/test_fetch_edgar.py
from pathlib import Path
from typing import Any

from pipelines.fetch_edgar import (
    ExtractedRisk,
    ExtractedSupplier,
    FilingExtractionResult,
    clean_filing_text,
    extract_target_sections,
    load_cache,
)


class _FakeFiling:
    """Minimal mock of an edgartools Filing for deterministic unit testing."""

    def __init__(self, obj_result: Any = None, raw_text: str = "") -> None:
        self._obj_result = obj_result
        self._raw_text = raw_text

    def obj(self) -> Any:
        return self._obj_result

    def text(self) -> str:
        return self._raw_text


class _FakeTenK:
    risk_factors = "We depend heavily on TSMC for wafer fabrication."
    business = "We design accelerated computing GPUs."


def test_clean_filing_text_normalizes_and_truncates() -> None:
    dirty = "Line 1   with   spaces\n\n\n\nLine 2"
    assert clean_filing_text(dirty, max_chars=100) == "Line 1 with spaces\n\nLine 2"
    assert len(clean_filing_text("A" * 500, max_chars=50)) == 50


def test_extract_target_sections_reads_10k_attributes() -> None:
    sections = extract_target_sections(_FakeFiling(obj_result=_FakeTenK()), "10-K")
    assert len(sections) == 2
    assert sections[0]["section"] == "Item 1A - Risk Factors"
    assert "TSMC" in sections[0]["text"]


def test_extract_target_sections_falls_back_to_plain_text_for_20f() -> None:
    raw = "Intro... Risk Factors: We rely exclusively on ASML EUV tools."
    sections = extract_target_sections(_FakeFiling(obj_result=None, raw_text=raw), "20-F")
    assert len(sections) == 1
    assert sections[0]["section"] == "Item 3.D - Risk Factors (20-F)"
    assert "ASML" in sections[0]["text"]


def test_pydantic_schema_and_cache_loader(tmp_path: Path) -> None:
    parsed = FilingExtractionResult(
        suppliers=[
            ExtractedSupplier(name="TSMC", criticality="HIGH", section="Item 1A"),
        ],
        risks=[
            ExtractedRisk(
                category="Foundry Concentration",
                severity="HIGH",
                summary="Single foundry risk.",
            ),
        ],
    )
    assert parsed.suppliers[0].criticality == "HIGH"

    cache_file = tmp_path / "edgar_10k.json"
    cache_file.write_text('[{"company": "nvda", "fiscal_year": 2025}]', encoding="utf-8")
    loaded = load_cache(cache_file)
    assert "NVDA" in loaded