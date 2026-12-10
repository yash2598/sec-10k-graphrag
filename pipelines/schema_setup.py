import logging
from typing import LiteralString
from neo4j import Driver

logger = logging.getLogger(__name__)

SCHEMA_STATEMENTS: tuple[LiteralString, ...] = (
    # 1. Uniqueness constraints (also automatically create fast B-tree lookup indexes)
    """
    CREATE CONSTRAINT company_cik_unique IF NOT EXISTS
    FOR (c:Company) REQUIRE c.cik IS UNIQUE
    """,
    """
    CREATE CONSTRAINT document_id_unique IF NOT EXISTS
    FOR (d:Document) REQUIRE d.doc_id IS UNIQUE
    """,
    """
    CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
    FOR (ch:Chunk) REQUIRE ch.chunk_id IS UNIQUE  
    """,
    """
    CREATE CONSTRAINT risk_id_unique IF NOT EXISTS
    FOR (r:RiskFactor) REQUIRE r.risk_id IS UNIQUE
    """,
    # 2. Fast property indexes for ticker & fiscal-year filtering
    """
    CREATE INDEX company_ticker_idx IF NOT EXISTS
    FOR (c:Company) ON (c.ticker)
    """,
    """
    CREATE INDEX chunk_ticker_fy_idx IF NOT EXISTS
    FOR (ch:Chunk) ON (ch.ticker, ch.fiscal_year)
    """,
    # 3. Native Neo4j HNSW Vector Index (1,536-dim text-embedding-3-small, cosine)
    """
    CREATE VECTOR INDEX sec_10k_chunks IF NOT EXISTS
    FOR (ch:Chunk) ON (ch.embedding)
    OPTIONS {
      indexConfig: {
        `vector.dimensions`: 1536,
        `vector.similarity_function`: 'cosine'
      }
    }
    """,
    # 4. Native Neo4j Lucene Full-Text (BM25) Index for exact SEC codes & jargon
    """
    CREATE FULLTEXT INDEX sec_10k_ft IF NOT EXISTS
    FOR (ch:Chunk) ON EACH [ch.text, ch.section]
    """,
)


def ensure_schema_and_indexes(driver: Driver, database: str = "neo4j") -> None:
    """Idempotently create all Neo4j constraints, HNSW vector, and BM25 full-text indexes."""
    with driver.session(database=database) as session:
        for stmt in SCHEMA_STATEMENTS:
            session.run(stmt).consume()
        # Wait briefly so newly created indexes transition to ONLINE before ingestion
        session.run("CALL db.awaitIndexes(30)").consume()
    logger.info("Verified all Neo4j constraints, vector index, and full-text index are ONLINE.")



# Add inside pipelines/schema_setup.py
def apply_schema(driver: Driver, database: str = "neo4j") -> None:
    """Apply all Neo4j constraints and indexes idempotently and wait until online."""
    with driver.session(database=database) as session:
        for stmt in SCHEMA_STATEMENTS:
            session.run(stmt).consume()
        session.run("CALL db.awaitIndexes(30)").consume()
