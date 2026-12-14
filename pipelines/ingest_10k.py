import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, LiteralString

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from neo4j import Driver, GraphDatabase

from pipelines.schema_setup import apply_schema

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("pipelines.ingest_10k")

BATCH_SIZE = 100

# Canonical SEC 10-digit CIK registry for public issuers & public suppliers
CANONICAL_ENTITIES: dict[str, dict[str, Any]] = {
    "NVDA": {
        "cik": "0001045810",
        "ticker": "NVDA",
        "name": "NVIDIA Corporation",
        "is_public": True,
    },
    "AAPL": {
        "cik": "0000320193",
        "ticker": "AAPL",
        "name": "Apple Inc.",
        "is_public": True,
    },
    "AMD": {
        "cik": "0000002488",
        "ticker": "AMD",
        "name": "Advanced Micro Devices, Inc.",
        "is_public": True,
    },
    "TSM": {
        "cik": "0001046179",
        "ticker": "TSM",
        "name": "Taiwan Semiconductor Manufacturing Company Limited",
        "is_public": True,
    },
    "ASML": {
        "cik": "0000937966",
        "ticker": "ASML",
        "name": "ASML Holding N.V.",
        "is_public": True,
    },
    "MSFT": {
        "cik": "0000789019",
        "ticker": "MSFT",
        "name": "Microsoft Corporation",
        "is_public": True,
    },
}

ENTITY_ALIASES: dict[str, str] = {
    "NVIDIA": "NVDA",
    "NVIDIA CORPORATION": "NVDA",
    "APPLE": "AAPL",
    "APPLE INC": "AAPL",
    "AMD": "AMD",
    "ADVANCED MICRO DEVICES": "AMD",
    "TSMC": "TSM",
    "TAIWAN SEMICONDUCTOR": "TSM",
    "TAIWAN SEMICONDUCTOR MANUFACTURING": "TSM",
    "ASML": "ASML",
    "ASML HOLDING": "ASML",
    "MICROSOFT": "MSFT",
    "MICROSOFT CORPORATION": "MSFT",
}

#
# Cypher Statements (PEP 675 LiteralString-safe)
#

EXISTING_HASHES_QUERY: LiteralString = """
    MATCH (ch:Chunk {ticker: $ticker, fiscal_year: $fiscal_year})
    RETURN ch.chunk_id AS chunk_id, ch.content_hash AS content_hash
    """

PRUNE_STALE_CHUNKS_QUERY: LiteralString = """
    MATCH (ch:Chunk {ticker: $ticker, fiscal_year: $fiscal_year})
    WHERE ch.chunk_id IN $stale_ids
    DETACH DELETE ch
    """

UPSERT_DOCUMENT_AND_CHUNKS: LiteralString = """
    MERGE (c:Company {cik: $cik})
    SET c.ticker = $ticker,
        c.name = $name,
        c.is_public = true

    MERGE (d:Document {doc_id: $doc_id})
    SET d.form_type = $form_type,
        d.fiscal_year = $fiscal_year,
        d.filing_date = $filing_date,
        d.ticker = $ticker

    MERGE (c)-[:FILED {fiscal_year: $fiscal_year}]->(d)

    WITH d
    UNWIND $chunks AS ch
    MERGE (chunk:Chunk {chunk_id: ch.chunk_id})
    SET chunk.ticker = $ticker,
        chunk.fiscal_year = $fiscal_year,
        chunk.section = ch.section,
        chunk.text = ch.text,
        chunk.content_hash = ch.content_hash,
        chunk.embedding = ch.embedding
    MERGE (d)-[:HAS_CHUNK]->(chunk)
    """

UPSERT_PUBLIC_SUPPLIER_LINK: LiteralString = """
    MATCH (c:Company {cik: $company_cik})
    MERGE (s:Supplier {cik: $supplier_cik})
    SET s:Company,
        s.ticker = $supplier_ticker,
        s.name = $supplier_name,
        s.is_public = true
    MERGE (c)-[r:DEPENDS_ON {fiscal_year: $fiscal_year}]->(s)
    SET r.dependency_type = $dependency_type,
        r.criticality = $criticality,
        r.evidence = $evidence,
        r.fiscal_year = $fiscal_year
    """

UPSERT_PRIVATE_SUPPLIER_LINK: LiteralString = """
    MATCH (c:Company {cik: $company_cik})
    MERGE (s:Supplier {cik: $supplier_cik})
    SET s.name = $supplier_name,
        s.is_public = false
    MERGE (c)-[r:DEPENDS_ON {fiscal_year: $fiscal_year}]->(s)
    SET r.dependency_type = $dependency_type,
        r.criticality = $criticality,
        r.evidence = $evidence,
        r.fiscal_year = $fiscal_year
    """

UPSERT_RISK_FACTOR: LiteralString = """
    MATCH (c:Company {cik: $company_cik})
    MERGE (rf:RiskFactor {risk_id: $risk_id})
    SET rf.category = $category,
        rf.severity = $severity,
        rf.summary = $summary,
        rf.fiscal_year = $fiscal_year,
        rf.ticker = $ticker
    MERGE (c)-[:HAS_RISK]->(rf)
    """

#
# Pure, Unit-Testable Helper Functions (Public API)
#
def resolve_entity(identifier: str, fallback_name: str | None = None) -> dict[str, Any]:
    """Resolve a ticker or company name to a canonical CIK or PRIVATE_<SLUG> record."""
    cleaned = re.sub(r"[^A-Za-z0-9\s]", "", identifier).strip().upper()
    canonical_key = ENTITY_ALIASES.get(cleaned, cleaned)
    if canonical_key in CANONICAL_ENTITIES:
        return dict(CANONICAL_ENTITIES[canonical_key])

    display_name = (fallback_name or identifier).strip()
    slug = re.sub(r"[^A-Z0-9]+", "_", display_name.upper()).strip("_") or "UNKNOWN"
    return {
        "cik": f"PRIVATE_{slug}",
        "ticker": None,
        "name": display_name,
        "is_public": False,
    }



def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[str]:
    """Split filing text while preserving natural text boundaries."""

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        strip_whitespace=True,
    )

    return splitter.split_text(text)



def compute_chunk_hash(
    section: str,
    text: str,
    embedding_model: str = "text-embedding-3-small",
) -> str:
    """Compute a deterministic SHA-256 fingerprint scoped to model + section + chunk text."""
    normalized = f"{embedding_model}::{section.strip()}::{text.strip()}"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def plan_chunk_delta(
    prepared_chunks: list[dict[str, Any]],
    existing_hashes: dict[str, str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Compare incoming chunks against stored Neo4j SHA-256 hashes.

    Returns:
        changed_chunks: Only new or modified chunks that require OpenAI embeddings.
        stale_chunk_ids: Previously stored chunk_ids no longer present in the filing.
    """
    active_ids = {ch["chunk_id"] for ch in prepared_chunks}
    changed_chunks = [
        ch
        for ch in prepared_chunks
        if existing_hashes.get(ch["chunk_id"]) != ch["content_hash"]
    ]
    stale_chunk_ids = sorted(set(existing_hashes.keys()) - active_ids)
    return changed_chunks, stale_chunk_ids


#
# Internal Orchestration Helpers (Single Responsibility)
#


def _build_chunk_records(
    filing: dict[str, Any],
    ticker: str,
    fiscal_year: int,
    embedding_model: str,
) -> list[dict[str, Any]]:
    """Split filing sections into deterministic chunk dicts with SHA-256 hashes."""
    records: list[dict[str, Any]] = []
    for sec_idx, sec in enumerate(filing.get("sections", [])):
        section_name = str(sec.get("section", "Item 1A"))
        for idx, piece in enumerate(chunk_text(str(sec.get("text", "")))):
            records.append(
                {
                    "chunk_id": f"{ticker}_{fiscal_year}_s{sec_idx}_c{idx}",
                    "section": section_name,
                    "text": piece,
                    "content_hash": compute_chunk_hash(section_name, piece, embedding_model),
                }
            )
    return records


def _fetch_existing_hashes(
    driver: Driver,
    database: str,
    ticker: str,
    fiscal_year: int,
) -> dict[str, str]:
    """Fetch stored (chunk_id -> content_hash) in a short read-only transaction."""
    with driver.session(database=database) as session:
        return session.execute_read(
            lambda tx: {
                str(r["chunk_id"]): str(r["content_hash"] or "")
                for r in tx.run(EXISTING_HASHES_QUERY, ticker=ticker, fiscal_year=fiscal_year)
            }
        )


def _embed_in_batches(
    chunks: list[dict[str, Any]],
    embeddings: OpenAIEmbeddings,
    batch_size: int = BATCH_SIZE,
) -> None:
    """Attach OpenAI embeddings to chunks in bounded batches (no DB connection held)."""
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embeddings.embed_documents([c["text"] for c in batch])
        for chunk, vec in zip(batch, vectors):
            chunk["embedding"] = vec


def _write_chunk_delta(
    driver: Driver,
    database: str,
    doc_params: dict[str, Any],
    changed_chunks: list[dict[str, Any]],
    stale_ids: list[str],
    batch_size: int = BATCH_SIZE,
) -> None:
    """Atomically upsert changed chunks in batches and prune stale chunk_ids."""
    batches = (
        [changed_chunks[i : i + batch_size] for i in range(0, len(changed_chunks), batch_size)]
        if changed_chunks
        else [[]]
    )

    def _tx(tx: Any) -> None:
        for batch in batches:
            tx.run(UPSERT_DOCUMENT_AND_CHUNKS, **doc_params, chunks=batch).consume()
        if stale_ids:
            tx.run(
                PRUNE_STALE_CHUNKS_QUERY,
                ticker=doc_params["ticker"],
                fiscal_year=doc_params["fiscal_year"],
                stale_ids=stale_ids,
            ).consume()

    with driver.session(database=database) as session:
        session.execute_write(_tx)


def _write_suppliers_and_risks(
    driver: Driver,
    database: str,
    filing: dict[str, Any],
    entity: dict[str, Any],
    fiscal_year: int,
) -> None:
    """Atomically upsert extracted Supplier dependencies and RiskFactor nodes."""
    ticker = str(entity["ticker"])
    company_cik = str(entity["cik"])

    def _tx(tx: Any) -> None:
        for sup in filing.get("suppliers", []):
            raw_id = str(sup.get("ticker") or sup.get("name") or "").strip()
            if not raw_id:
                continue
            sup_entity = resolve_entity(raw_id, fallback_name=sup.get("name"))
            if sup_entity["cik"] == company_cik:
                continue  # Skip accidental self-loops

            common_params = {
                "company_cik": company_cik,
                "supplier_cik": sup_entity["cik"],
                "supplier_name": sup_entity["name"],
                "dependency_type": str(sup.get("dependency_type", "Supply Chain")),
                "criticality": str(sup.get("criticality", "HIGH")).upper(),
                "evidence": str(sup.get("evidence", "")),
                "fiscal_year": fiscal_year,
            }
            if sup_entity["is_public"]:
                tx.run(
                    UPSERT_PUBLIC_SUPPLIER_LINK,
                    **common_params,
                    supplier_ticker=sup_entity["ticker"],
                ).consume()
            else:
                tx.run(UPSERT_PRIVATE_SUPPLIER_LINK, **common_params).consume()

        for idx, risk in enumerate(filing.get("risk_factors", [])):
            category = str(risk.get("category", "Operational"))
            summary = str(risk.get("summary", "")).strip()
            if not summary:
                continue
            tx.run(
                UPSERT_RISK_FACTOR,
                company_cik=company_cik,
                risk_id=f"{ticker}_{fiscal_year}_risk_{idx}",
                category=category,
                severity=str(risk.get("severity", "HIGH")).upper(),
                summary=summary,
                fiscal_year=fiscal_year,
                ticker=ticker,
            ).consume()

    with driver.session(database=database) as session:
        session.execute_write(_tx)


def normalize_filing_record(
    filing: dict[str, Any],
) -> dict[str, Any]:
    """Normalize supported fetcher and sample-data formats."""

    ticker = filing.get("ticker") or filing.get("company")

    if not ticker:
        raise ValueError(
            "Filing record must contain 'ticker' or 'company'"
        )

    fiscal_year = filing.get("fiscal_year")

    if fiscal_year is None:
        raise ValueError("Filing record is missing fiscal_year")

    sections = filing.get("sections", [])
    suppliers = filing.get("suppliers", [])
    risks = filing.get("risk_factors") or filing.get("risks", [])

    if not isinstance(sections, list):
        raise ValueError("sections must be a list")

    if not isinstance(suppliers, list):
        raise ValueError("suppliers must be a list")

    if not isinstance(risks, list):
        raise ValueError("risks must be a list")

    return {
        **filing,
        "ticker": str(ticker).strip().upper(),
        "fiscal_year": int(fiscal_year),
        "sections": sections,
        "suppliers": suppliers,
        "risk_factors": risks,
    }



def _ingest_single_filing(
    driver: Driver,
    database: str,
    embeddings: OpenAIEmbeddings,
    filing: dict[str, Any],
) -> None:
    """Ingest one cached SEC filing with SHA-256 delta embedding and atomic writes."""
    filing = normalize_filing_record(filing)
    raw_ticker = filing["ticker"]
    entity = resolve_entity(raw_ticker, fallback_name=filing.get("company_name"))
    if not entity["is_public"]:
        logger.warning("Skipping non-canonical ticker %s (add to CANONICAL_ENTITIES).", raw_ticker)
        return

    ticker = str(entity["ticker"])
    fiscal_year = int(filing["fiscal_year"])
    form_type = str(filing.get("form_type", "10-K"))
    filing_date = str(filing.get("filing_date", ""))
    embedding_model = getattr(embeddings, "model", "text-embedding-3-small")

    # 1. Build chunks + read existing Neo4j hashes (short read tx)
    prepared_chunks = _build_chunk_records(filing, ticker, fiscal_year, embedding_model)
    if not prepared_chunks:
        raise ValueError(
            f"[{ticker} FY{fiscal_year}] "
            "No chunks generated. Refusing to modify existing Neo4j data."
        )
    existing_hashes = _fetch_existing_hashes(driver, database, ticker, fiscal_year)
    changed_chunks, stale_ids = plan_chunk_delta(prepared_chunks, existing_hashes)

    # 2. Call OpenAI ONLY for changed chunks (0 tokens if unchanged; no DB lock held)
    if changed_chunks:
        _embed_in_batches(changed_chunks, embeddings)
        logger.info(
            "[%s FY%s] Embedded %d/%d changed chunks (skipped %d unchanged).",
            ticker,
            fiscal_year,
            len(changed_chunks),
            len(prepared_chunks),
            len(prepared_chunks) - len(changed_chunks),
        )
    else:
        logger.info(
            "[%s FY%s] 0/%d chunks changed - skipped OpenAI embeddings ($0).",
            ticker,
            fiscal_year,
            len(prepared_chunks),
        )

    # 3. Atomic write of Company/Document/Chunks + stale-chunk pruning
    doc_params = {
        "cik": entity["cik"],
        "ticker": ticker,
        "name": entity["name"],
        "doc_id": f"{ticker}_{form_type}_{fiscal_year}",
        "form_type": form_type,
        "fiscal_year": fiscal_year,
        "filing_date": filing_date,
    }
    _write_chunk_delta(driver, database, doc_params, changed_chunks, stale_ids)
    if stale_ids:
        logger.info("[%s FY%s] Pruned %d stale chunks.", ticker, fiscal_year, len(stale_ids))

    # 4. Atomic write of Supplier edges + RiskFactor nodes
    _write_suppliers_and_risks(driver, database, filing, entity, fiscal_year)


#
# CLI Entrypoint
#
def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    load_dotenv(repo_root / ".env", override=True)

    data_path = Path(os.getenv("EDGAR_DATA_PATH", str(repo_root / "data" / "edgar_10k.json")))
    if not data_path.exists():
        raise FileNotFoundError(
            f"Cached filing file not found at {data_path}. Run `python -m pipelines.fetch_edgar` first."
        )

    neo4j_uri = os.environ["NEO4J_URI"]
    neo4j_user = os.getenv("NEO4J_WRITE_USER", "neo4j")
    neo4j_password = os.environ["NEO4J_WRITE_PASSWORD"]
    neo4j_database = os.getenv("NEO4J_DATABASE", "neo4j")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    raw = json.loads(data_path.read_text(encoding="utf-8"))
    filings: list[dict[str, Any]] = list(raw.values()) if isinstance(raw, dict) else list(raw)

    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=os.environ["OPENAI_API_KEY"],  # type: ignore[arg-type]
        timeout=30.0,
        max_retries=2,
    )

    with GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password)) as driver:
        driver.verify_connectivity()
        apply_schema(driver, database=neo4j_database)
        for filing in filings:
            _ingest_single_filing(driver, neo4j_database, embeddings, filing)

    logger.info("Ingestion complete for %d filings.", len(filings))


if __name__ == "__main__":
    main()