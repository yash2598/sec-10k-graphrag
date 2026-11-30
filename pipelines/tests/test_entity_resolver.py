import pytest
from pipelines.entity_resolver import resolve_entity
from pipelines.ingest_10k import build_chunk_id, compute_content_hash


@pytest.mark.parametrize(
    "alias",
    [
        "TSMC",
        "Taiwan Semiconductor",
        "Taiwan Semiconductor Manufacturing Company, Limited",
        "taiwan semiconductor manufacturing co.",
    ],
)
def test_tsmc_aliases_resolve_to_single_canonical_cik(alias: str) -> None:
    entity = resolve_entity(alias)
    assert entity.cik == "0001046179"
    assert entity.ticker == "TSM"
    assert entity.is_public is True


def test_private_supplier_generates_deterministic_id() -> None:
    e1 = resolve_entity("Acme Precision Optics, LLC.")
    e2 = resolve_entity("acme precision optics llc")
    assert e1.cik == e2.cik
    assert e1.cik.startswith("PRIVATE-")
    assert e1.is_public is False


def test_chunk_id_and_hash_are_deterministic() -> None:
    id1 = build_chunk_id("0001045810", 2025, "Item 1A - Risk Factors", 0)
    id2 = build_chunk_id("0001045810", 2025, "Item 1A - Risk Factors", 0)
    assert id1 == id2 == "0001045810_FY2025_ITEM_1A___RISK_FACTORS_0000"
    assert compute_content_hash("test") == compute_content_hash("test")