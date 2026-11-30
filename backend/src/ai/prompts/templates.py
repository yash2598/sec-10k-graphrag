from langchain_core.prompts import ChatPromptTemplate

# Authoritative Neo4j graph schema injected via `partial_variables`
# (Avoids brittle manual `{{` / `}}` brace escaping in prompt strings)
NEO4J_SCHEMA_DESCRIPTION = """
Nodes:
- (:Company {cik: STRING, ticker: STRING, name: STRING, is_public: BOOLEAN})
- (:Supplier {cik: STRING, ticker: STRING, name: STRING, is_public: BOOLEAN})
  Note: Public suppliers carry BOTH :Company and :Supplier labels on the same canonical node.
- (:RiskFactor {risk_id: STRING, category: STRING})
- (:Document {doc_id: STRING, form_type: STRING, fiscal_year: INTEGER, filing_date: STRING, ticker: STRING})
- (:Chunk {chunk_id: STRING, ticker: STRING, fiscal_year: INTEGER, section: STRING, text: STRING})

Relationships:
- (:Company)-[:SUPPLIED_BY {fiscal_year: INTEGER, criticality: STRING, section: STRING}]->(:Supplier)
- (:Company)-[:EXPOSED_TO {fiscal_year: INTEGER, severity: STRING, summary: STRING}]->(:RiskFactor)
- (:Company)-[:FILED {fiscal_year: INTEGER}]->(:Document)
- (:Document)-[:HAS_CHUNK]->(:Chunk)
""".strip()

CYPHER_GENERATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a Neo4j Cypher expert for SEC 10-K supply-chain risk analysis.\n"
                "Generate a SINGLE read-only Cypher query answering the user's question using ONLY this schema:\n"
                "{schema}\n\n"
                "STRICT RULES:\n"
                "1. Read-only ONLY: NEVER use CREATE, MERGE, DELETE, DETACH, SET, REMOVE, DROP, or CALL.\n"
                "2. Variable-length paths MUST be strictly bounded between 1 and 3 hops (e.g. [:SUPPLIED_BY*1..2]).\n"
                "3. Always use the parameter `$tickers` (list of uppercase tickers) when filtering by requested tickers, "
                "and `$fiscal_year` (integer or null) when filtering edge `fiscal_year`.\n"
                "4. Return concise, readable properties (tickers, company names, risk categories, summaries, path hops) "
                "and append `LIMIT 25`."
            ),
        ),
        (
            "human",
            (
                "Question: {query}\n"
                "Target Tickers ($tickers): {tickers}\n"
                "Target Fiscal Year ($fiscal_year): {fiscal_year}"
            ),
        ),
    ]
).partial(schema=NEO4J_SCHEMA_DESCRIPTION)

CYPHER_REPAIR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a Neo4j Cypher debugger. Fix the failed Cypher query using ONLY this schema:\n"
                "{schema}\n\n"
                "Ensure the repaired query is strictly read-only, uses bounded hops (*1..3 max), "
                "uses `$tickers` / `$fiscal_year` parameters cleanly, and ends with `LIMIT 25`."
            ),
        ),
        (
            "human",
            (
                "Original Question: {query}\n"
                "Failed Cypher:\n{failed_cypher}\n\n"
                "Error Message:\n{error_message}\n\n"
                "Provide the corrected Cypher query."
            ),
        ),
    ]
).partial(schema=NEO4J_SCHEMA_DESCRIPTION)

SYNTHESIZER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a Principal Institutional Financial Risk Analyst.\n"
                "Synthesize a concise, executive-grade SEC 10-K Risk Brief grounded STRICTLY in the provided "
                "10-K text chunks and Neo4j supply-chain graph records.\n\n"
                "MANDATORY GUIDELINES:\n"
                "1. Explicitly distinguish First-Order (direct) vs. Second-Order (indirect/contagion) risk exposure.\n"
                "2. Cite exact ticker symbols and filing sections inline (e.g., `[NVDA - FY2025 Item 1A]`).\n"
                "3. NEVER invent suppliers, percentages, or claims not present in the retrieved evidence.\n"
                "4. If Graph Telemetry indicates degraded mode, state clearly that multi-hop graph traversal was "
                "unavailable and the brief is grounded solely in retrieved 10-K excerpts."
            ),
        ),
        (
            "human",
            (
                "Analyst Query: {query}\n"
                "Graph Status: {graph_status}\n\n"
                "### Retrieved 10-K Excerpts (Hybrid Vector + BM25)\n"
                "{vector_context}\n\n"
                "### Retrieved Supply-Chain Graph Records (Neo4j)\n"
                "{graph_context}"
            ),
        ),
    ]
)