import argparse
import hashlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from neo4j import Driver, GraphDatabase
from openai import OpenAI

from pipelines.entity_resolver import resolve_entity
from pipelines.schema_setup import ensure_schema_and_indexes

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("sec_10k_etl")

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_BATCH_SIZE = 64


def compute_content_hash(text: str) -> str:
    """SHA-256 fingerprint of chunk text to skip redundant OpenAI embedding calls."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_chunk_id(cik: str, fiscal_year: int, section: str, idx: int) -> str:
    """Deterministic chunk identifier for idempotent MERGE."""
    sec_slug = "".join(c if c.isalnum() else "_" for c in section).strip("_").upper()
    return f"{cik}_FY{fiscal_year}_{sec_slug}_{idx:04d}"


def fetch_existing_chunk_hashes(driver: Driver, database: str) -> dict[str, str]:
    """Return {chunk_id: content_hash} for chunks that already have embeddings stored."""
    query = """
    MATCH (ch:Chunk)
    WHERE ch.embedding IS NOT NULL AND ch.content_hash IS NOT NULL
    RETURN ch.chunk_id AS chunk_id, ch.content_hash AS content_hash
    """
    records, _, _ = driver.execute_query(query, database_=database)
    return {r["chunk_id"]: r["content_hash"] for r in records}


def embed_texts_batched(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Embed chunk texts in bounded batches to respect OpenAI rate and token limits."""
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[i : i + EMBEDDING_BATCH_SIZE]
        resp = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        embeddings.extend([item.embedding for item in resp.data])
    return embeddings


def ingest_filings(
    filings: list[dict[str, Any]],
    driver: Driver,
    openai_client: OpenAI,
    database: str = "neo4j",
) -> dict[str, int]:
    """
    Idempotently ingest 10-K companies, documents, chunks, suppliers, and risk factors.
    - Canonicalizes all company & supplier names via SEC CIK.
    - Attaches `fiscal_year` to edges to prevent temporal contamination across years.
    - Skips re-embedding chunks whose content_hash has not changed.
    """
    ensure_schema_and_indexes(driver, database=database)
    existing_hashes = fetch_existing_chunk_hashes(driver, database=database)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks_to_embed: list[dict[str, Any]] = []
    skipped_chunks = 0

    with driver.session(database=database) as session:
        for filing in filings:
            company = resolve_entity(filing["company"])
            fy = int(filing["fiscal_year"])
            filing_date = filing["filing_date"]
            doc_id = f"{company.cik}_10K_FY{fy}"

            # 1. Upsert canonical Company & 10-K Document
            session.run(
                """
                MERGE (c:Company {cik: $cik})
                SET c.ticker = coalesce($ticker, c.ticker),
                    c.name = $name,
                    c.is_public = $is_public
                MERGE (d:Document {doc_id: $doc_id})
                SET d.form_type = '10-K',
                    d.fiscal_year = $fy,
                    d.filing_date = $filing_date,
                    d.ticker = $ticker
                MERGE (c)-[:FILED {fiscal_year: $fy}]->(d)
                """,
                cik=company.cik,
                ticker=company.ticker,
                name=company.canonical_name,
                is_public=company.is_public,
                doc_id=doc_id,
                fy=fy,
                filing_date=filing_date,
            ).consume()

            # 2. Upsert canonical Suppliers with point-in-time fiscal_year edge
            for sup in filing.get("suppliers", []):
                supplier_entity = resolve_entity(sup["name"])
                session.run(
                    """
                    MATCH (c:Company {cik: $company_cik})
                    MERGE (s:Company {cik: $supplier_cik})
                    SET s.ticker = coalesce($supplier_ticker, s.ticker),
                        s.name = $supplier_name,
                        s.is_public = $supplier_is_public,
                        s:Supplier
                    MERGE (c)-[r:SUPPLIED_BY {fiscal_year: $fy}]->(s)
                    SET r.criticality = $criticality,
                        r.section = $section,
                        r.filing_date = $filing_date
                    """,
                    company_cik=company.cik,
                    supplier_cik=supplier_entity.cik,
                    supplier_ticker=supplier_entity.ticker,
                    supplier_name=supplier_entity.canonical_name,
                    supplier_is_public=supplier_entity.is_public,
                    fy=fy,
                    criticality=sup.get("criticality", "MEDIUM"),
                    section=sup.get("section", "Item 1A"),
                    filing_date=filing_date,
                ).consume()

            # 3. Upsert RiskFactors scoped by fiscal_year
            for risk in filing.get("risks", []):
                risk_key = f"{risk['category'].strip().lower()}"
                risk_id = hashlib.sha256(risk_key.encode("utf-8")).hexdigest()[:12]
                session.run(
                    """
                    MATCH (c:Company {cik: $cik})
                    MERGE (rf:RiskFactor {risk_id: $risk_id})
                    SET rf.category = $category
                    MERGE (c)-[r:EXPOSED_TO {fiscal_year: $fy}]->(rf)
                    SET r.severity = $severity,
                        r.summary = $summary,
                        r.filing_date = $filing_date
                    """,
                    cik=company.cik,
                    risk_id=risk_id,
                    category=risk["category"],
                    fy=fy,
                    severity=risk.get("severity", "MEDIUM"),
                    summary=risk.get("summary", ""),
                    filing_date=filing_date,
                ).consume()

            # 4. Chunk sections and queue only new/modified chunks for embedding
            for sec in filing.get("sections", []):
                section_name = sec["section"]
                splits = splitter.split_text(sec["text"])
                for idx, chunk_text in enumerate(splits):
                    chunk_id = build_chunk_id(company.cik, fy, section_name, idx)
                    content_hash = compute_content_hash(chunk_text)

                    if existing_hashes.get(chunk_id) == content_hash:
                        skipped_chunks += 1
                        continue

                    chunks_to_embed.append(
                        {
                            "chunk_id": chunk_id,
                            "doc_id": doc_id,
                            "cik": company.cik,
                            "ticker": company.ticker or "PRIVATE",
                            "fiscal_year": fy,
                            "section": section_name,
                            "text": chunk_text,
                            "content_hash": content_hash,
                        }
                    )

        # 5. Batch-embed new/changed chunks and upsert into Neo4j
        if chunks_to_embed:
            logger.info("Embedding %d new/updated chunks...", len(chunks_to_embed))
            vectors = embed_texts_batched(openai_client, [c["text"] for c in chunks_to_embed])
            for chunk, vector in zip(chunks_to_embed, vectors):
                chunk["embedding"] = vector

            session.run(
                """
                UNWIND $chunks AS row
                MATCH (d:Document {doc_id: row.doc_id})
                MERGE (ch:Chunk {chunk_id: row.chunk_id})
                SET ch.text = row.text,
                    ch.section = row.section,
                    ch.ticker = row.ticker,
                    ch.cik = row.cik,
                    ch.fiscal_year = row.fiscal_year,
                    ch.content_hash = row.content_hash,
                    ch.embedding = row.embedding
                MERGE (d)-[:HAS_CHUNK]->(ch)
                """,
                chunks=chunks_to_embed,
            ).consume()

    stats = {"embedded_chunks": len(chunks_to_embed), "skipped_chunks": skipped_chunks}
    logger.info("Ingestion complete: %s", stats)
    return stats


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Offline SEC 10-K GraphRAG ETL")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("pipelines/sample_10k_data.json"),
        help="Path to structured 10-K JSON filings",
    )
    args = parser.parse_args()

    uri = os.environ["NEO4J_URI"]
    user = os.getenv("NEO4J_WRITE_USER", os.environ["NEO4J_READ_USER"])
    password = os.getenv("NEO4J_WRITE_PASSWORD", os.environ["NEO4J_READ_PASSWORD"])
    database = os.getenv("NEO4J_DATABASE", "neo4j")

    filings = json.loads(args.input.read_text(encoding="utf-8"))
    openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        ingest_filings(filings, driver, openai_client, database=database)
    finally:
        driver.close()


if __name__ == "__main__":
    main()