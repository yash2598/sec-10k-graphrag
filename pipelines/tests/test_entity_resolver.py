import pytest
from pipelines.entity_resolver import resolve_entity
from pipelines.ingest_10k import compute_chunk_hash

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


def test_chunk_hash_is_deterministic() -> None:
    hash1 = compute_chunk_hash("test", "This is a test chunk", 'gpt-mini')
    hash2 = compute_chunk_hash("test", "This is a test chunk", 'gpt-mini')

    assert hash1 == hash2