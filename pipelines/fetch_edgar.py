import argparse
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from edgar import Company, set_identity
from openai import OpenAI
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("sec_edgar_fetcher")

EXTRACTION_MODEL = "gpt-4o-mini"
MAX_SECTION_CHARS_FOR_CHUNKING = 40_000  # Keeps Neo4j chunk count bounded per filing
MAX_CONTEXT_CHARS_FOR_LLM = 24_000      # Controls extraction token cost (~6k tokens)
SEC_POLITE_DELAY_S = 0.25               # Stays well under SEC's 10 req/sec fair-access cap


# --- Pydantic Structured Output Contracts ---

class ExtractedSupplier(BaseModel):
    name: str = Field(..., description="Exact supplier/foundry/equipment vendor name mentioned in the filing.")
    criticality: Literal["HIGH", "MEDIUM", "LOW"] = Field(
        ..., description="HIGH if single-source or materially revenue-impacting; else MEDIUM/LOW."
    )
    section: str = Field(default="Item 1A", description="Filing section where dependency is disclosed.")


class ExtractedRisk(BaseModel):
    category: str = Field(
        ...,
        description="Concise normalized risk category (e.g., 'Geopolitical / Foundry Concentration', 'Export Controls').",
    )
    severity: Literal["HIGH", "MEDIUM", "LOW"]
    summary: str = Field(..., description="One-sentence factual summary grounded strictly in the filing text.")


class FilingExtractionResult(BaseModel):
    suppliers: list[ExtractedSupplier] = Field(default_factory=list)
    risks: list[ExtractedRisk] = Field(default_factory=list)


# --- Section Parsing Helpers ---

def clean_filing_text(raw_text: str, max_chars: int = MAX_SECTION_CHARS_FOR_CHUNKING) -> str:
    """Normalize whitespace, strip XBRL/table noise, and cap length cleanly."""
    text = re.sub(r"[ \t]+", " ", raw_text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:max_chars]


def extract_target_sections(filing: Any, form_type: str) -> list[dict[str, str]]:
    """
    Extract Business and Risk Factor sections from either Form 10-K (U.S.) or Form 20-F (Foreign).
    Uses edgartools structured accessors first, falling back to full-text regex slicing if needed.
    """
    sections: list[dict[str, str]] = []
    filing_obj = None

    try:
        filing_obj = filing.obj()
    except Exception as exc:
        logger.warning("Structured filing.obj() parse failed for %s: %s", form_type, exc)

    if form_type == "10-K" and filing_obj is not None:
        item_1a = getattr(filing_obj, "risk_factors", None) or _safe_getitem(filing_obj, "Item 1A")
        item_1 = getattr(filing_obj, "business", None) or _safe_getitem(filing_obj, "Item 1")

        if item_1a:
            sections.append({"section": "Item 1A - Risk Factors", "text": clean_filing_text(str(item_1a))})
        if item_1:
            sections.append({"section": "Item 1 - Business", "text": clean_filing_text(str(item_1), 20_000)})

    elif form_type == "20-F" and filing_obj is not None:
        # Foreign private issuers (e.g., TSM, ASML) report Risk Factors under Item 3 / Item 3.D
        item_3d = _safe_getitem(filing_obj, "Item 3.D") or _safe_getitem(filing_obj, "Item 3")
        item_4 = _safe_getitem(filing_obj, "Item 4")

        if item_3d:
            sections.append({"section": "Item 3.D - Risk Factors (20-F)", "text": clean_filing_text(str(item_3d))})
        if item_4:
            sections.append({"section": "Item 4 - Company Info (20-F)", "text": clean_filing_text(str(item_4), 20_000)})

    # Fallback: slice Risk Factors from plain text if structured HTML anchors were non-standard
    if not sections:
        logger.info("Falling back to plain-text Risk Factors extraction for %s", form_type)
        full_text = filing.text() or ""
        match = re.search(r"(item\s+1a\.?\s+risk\s+factors|risk\s+factors)", full_text, re.IGNORECASE)
        snippet = full_text[match.start() :] if match else full_text
        cleaned = clean_filing_text(snippet)
        if cleaned:
            label = "Item 1A - Risk Factors" if form_type == "10-K" else "Item 3.D - Risk Factors (20-F)"
            sections.append({"section": label, "text": cleaned})

    return sections


def _safe_getitem(obj: Any, key: str) -> Any:
    try:
        return obj[key]
    except Exception:
        return None


# --- LLM Structured Entity Extraction ---

def extract_entities_with_llm(
    client: OpenAI,
    ticker: str,
    sections: list[dict[str, str]],
) -> FilingExtractionResult:
    """Extract grounded supply-chain dependencies and risk factors using Pydantic Structured Outputs."""
    combined_text = "\n\n".join(f"### {s['section']}\n{s['text']}" for s in sections)
    truncated_context = combined_text[:MAX_CONTEXT_CHARS_FOR_LLM]

    completion = client.beta.chat.completions.parse(
        model=EXTRACTION_MODEL,
        temperature=0.0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an institutional SEC filings analyst. Extract ONLY explicitly named "
                    "third-party suppliers, foundries, or critical equipment vendors (do not list "
                    "the filing company itself as its own supplier) and the top material risk factors "
                    "grounded strictly in the provided SEC filing excerpts."
                ),
            },
            {
                "role": "user",
                "content": f"Ticker: {ticker}\n\nSEC Filing Excerpts:\n{truncated_context}",
            },
        ],
        response_format=FilingExtractionResult,
    )

    parsed = completion.choices[0].message.parsed
    return parsed if parsed is not None else FilingExtractionResult()


# --- End-to-End Ticker Fetcher with Silver Caching ---


def fetch_latest_filing_for_ticker(
    ticker: str,
    openai_client: OpenAI,
) -> dict[str, Any] | None:
    """Fetch the latest original 10-K / 20-F, excluding amendments."""

    company = Company(ticker)

    # Prefer the original 10-K, not a 10-K/A amendment.
    form_type = "10-K"
    filings = company.get_filings(form="10-K")

    if filings and len(filings) > 0:
        filings = filings.filter(form="10-K", amendments=False)

    # Fall back to the original 20-F for foreign issuers.
    if not filings or len(filings) == 0:
        form_type = "20-F"
        filings = company.get_filings(form="20-F")

        if filings and len(filings) > 0:
            filings = filings.filter(form="20-F", amendments=False)

    if not filings or len(filings) == 0:
        logger.warning(
            "No original 10-K or 20-F filing found for %s",
            ticker,
        )
        return None

    # Filings are ordered newest first.
    latest = filings[0]

    if latest is None:
        logger.warning("Latest filing returned None for %s", ticker)
        return None

    # Verify that an amendment was not selected.
    selected_form = str(getattr(latest, "form", "")).upper()
    if selected_form != form_type:
        logger.error(
            "Expected original %s but selected %s for %s",
            form_type,
            selected_form,
            ticker,
        )
        return None

    filing_date = str(latest.filing_date)

    # Fiscal year must come from the reporting period,
    # not the date on which the filing was submitted.
    period_of_report = getattr(latest, "period_of_report", None)

    if not period_of_report:
        logger.error(
            "Missing period_of_report for %s filing dated %s",
            ticker,
            filing_date,
        )
        return None

    period_of_report = str(period_of_report)

    try:
        fiscal_year = int(period_of_report[:4])
    except (TypeError, ValueError):
        logger.error(
            "Invalid period_of_report '%s' for %s",
            period_of_report,
            ticker,
        )
        return None

    logger.info(
        "Selected original %s for %s | filed=%s | period=%s | FY%s",
        form_type,
        ticker,
        filing_date,
        period_of_report,
        fiscal_year,
    )

    sections = extract_target_sections(latest, form_type)

    if not sections:
        logger.warning("Could not extract sections for %s", ticker)
        return None

    extracted = extract_entities_with_llm(
        openai_client,
        ticker,
        sections,
    )

    logger.info(
        "Extracted %d suppliers and %d risks for %s",
        len(extracted.suppliers),
        len(extracted.risks),
        ticker,
    )

    return {
        "company": ticker.upper(),
        "fiscal_year": fiscal_year,
        "filing_date": filing_date,
        "period_of_report": period_of_report,
        "form_type": form_type,
        "sections": sections,
        "suppliers": [s.model_dump() for s in extracted.suppliers],
        "risks": [r.model_dump() for r in extracted.risks],
    }


def load_cache(output_path: Path) -> dict[str, dict[str, Any]]:
    """Load existing Silver-layer JSON keyed by ticker to avoid redundant SEC/LLM calls."""
    if not output_path.exists():
        return {}
    records = json.loads(output_path.read_text(encoding="utf-8"))
    return {r["company"].upper(): r for r in records}


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Fetch real SEC 10-K / 20-F filings via EDGAR")
    parser.add_argument(
        "--tickers",
        nargs="+", 
        default=["NVDA", "AAPL", "AMD", "TSM", "ASML"],
        help="List of stock tickers to fetch (supports both U.S. 10-K and foreign 20-F)",
    )
    parser.add_argument(
        "--output", 
        type=Path,
        default=Path("data/edgar_10k.json"), 
        help="Destination Silver-layer JSON file consumed by pipelines/ingest_10k.py",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch and re-extract tickers even if already cached in --output",
    )
    args = parser.parse_args()

    identity = os.getenv("SEC_EDGAR_IDENTITY")
    if not identity or "example.com" in identity:
        logger.error("Set a real SEC_EDGAR_IDENTITY='Name email@domain.com' in .env before fetching.")
        sys.exit(1)

    set_identity(identity)
    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    cached = {} if args.force else load_cache(args.output)
    results: dict[str, dict[str, Any]] = dict(cached)

    for raw_ticker in args.tickers:
        ticker = raw_ticker.upper()
        if ticker in results and not args.force:
            logger.info("Skipping %s (already cached in %s; use --force to refresh)", ticker, args.output)
            continue

        record = fetch_latest_filing_for_ticker(ticker, openai_client)
        if record:
            results[ticker] = record
        time.sleep(SEC_POLITE_DELAY_S)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(list(results.values()), indent=2), encoding="utf-8")
    logger.info("Saved %d filings to %s", len(results), args.output)


if __name__ == "__main__":
    main()