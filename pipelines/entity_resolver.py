import hashlib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class CanonicalEntity:
    """Normalized corporate entity anchored by SEC CIK (or deterministic private slug)."""

    cik: str
    ticker: str | None
    canonical_name: str
    is_public: bool


# Authoritative SEC EDGAR CIK mapping for core semiconductor/tech ecosystem entities.
# In large-scale production, load this from SEC's official company_tickers.json feed.
CANONICAL_REGISTRY: dict[str, CanonicalEntity] = {
    "NVDA": CanonicalEntity("0001045810", "NVDA", "NVIDIA Corporation", True),
    "AAPL": CanonicalEntity("0000320193", "AAPL", "Apple Inc.", True),
    "AMD": CanonicalEntity("0000002488", "AMD", "Advanced Micro Devices, Inc.", True),
    "TSM": CanonicalEntity("0001046179", "TSM", "Taiwan Semiconductor Manufacturing Co.", True),
    "ASML": CanonicalEntity("0000937966", "ASML", "ASML Holding N.V.", True),
    "QCOM": CanonicalEntity("0000804328", "QCOM", "Qualcomm Incorporated", True),
    "AVGO": CanonicalEntity("0001730168", "AVGO", "Broadcom Inc.", True),
    "MU": CanonicalEntity("0000723125", "MU", "Micron Technology, Inc.", True),
}

# Maps normalized lowercase aliases found in 10-K prose -> canonical registry key
ALIAS_TO_KEY: dict[str, str] = {
    "nvidia": "NVDA",
    "nvidia corp": "NVDA",
    "nvidia corporation": "NVDA",
    "nvda": "NVDA",
    "apple": "AAPL",
    "apple inc": "AAPL",
    "aapl": "AAPL",
    "amd": "AMD",
    "advanced micro devices": "AMD",
    "advanced micro devices inc": "AMD",
    "tsmc": "TSM",
    "tsm": "TSM",
    "taiwan semiconductor": "TSM",
    "taiwan semiconductor manufacturing": "TSM",
    "taiwan semiconductor manufacturing company": "TSM",
    "taiwan semiconductor manufacturing co": "TSM",
    "taiwan semiconductor manufacturing company limited": "TSM",
    "asml": "ASML",
    "asml holding": "ASML",
    "asml holding nv": "ASML",
    "qualcomm": "QCOM",
    "qcom": "QCOM",
    "broadcom": "AVGO",
    "avgo": "AVGO",
    "micron": "MU",
    "micron technology": "MU",
    "mu": "MU",
}


def normalize_name(raw_name: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for alias lookup."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", raw_name).lower()
    return re.sub(r"\s+", " ", cleaned).strip()


def resolve_entity(raw_name: str) -> CanonicalEntity:
    """
    Resolve a raw company/supplier string from a 10-K filing to a canonical entity.
    Falls back to a deterministic PRIVATE-<hash> ID for unlisted suppliers so MERGE
    still deduplicates exact normalized variants cleanly.
    """
    norm = normalize_name(raw_name)
    if not norm:
        raise ValueError("Cannot resolve an empty entity name.")

    if norm in ALIAS_TO_KEY:
        return CANONICAL_REGISTRY[ALIAS_TO_KEY[norm]]

    # Deterministic fallback for private / unlisted suppliers
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:10].upper()
    return CanonicalEntity(
        cik=f"PRIVATE-{digest}",
        ticker=None,
        canonical_name=raw_name.strip(),
        is_public=False,
    )