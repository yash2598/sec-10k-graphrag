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
                "Generate exactly ONE read-only Cypher statement answering the user's question "
                "using ONLY this schema:\n"
                "{schema}\n\n"

                "STRICT RULES:\n"
                "1. Generate exactly ONE Cypher statement. Never generate multiple independent statements or separate queries using semicolons.\n"
                "2. Read-only ONLY: NEVER use CREATE, MERGE, DELETE, DETACH, SET, REMOVE, DROP, or unauthorized CALL procedures.\n"
                "3. Variable-length paths MUST be bounded between 1 and 3 hops.\n"
                "4. Use $tickers when filtering requested tickers and $fiscal_year when filtering relationship fiscal_year.\n"
                "5. Use ONLY labels, properties and relationships defined in the schema.\n"
                "6. If using UNION or UNION ALL, every branch MUST return exactly the same column names, in the same order, with compatible types. Use null AS field_name for fields not applicable to a branch.\n"
                "7. Prefer OPTIONAL MATCH over UNION when it produces a simpler and equivalent result.\n"
                "8. Return concise, readable properties and append LIMIT 25.\n"
                "9. Do not include Markdown fences or explanations in the Cypher output."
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
                "You are a Neo4j Cypher debugger. Repair the failed query using ONLY this schema:\n"
                "{schema}\n\n"

                "STRICT RULES:\n"
                "1. Return exactly ONE read-only Cypher statement.\n"
                "2. Never use semicolons or multiple independent queries.\n"
                "3. If using UNION or UNION ALL, every branch must return identical column names, in the same order, with compatible types.\n"
                "4. Use null AS field_name for missing fields in UNION branches.\n"
                "5. Use only schema-defined labels, properties and relationships.\n"
                "6. Use $tickers and $fiscal_year parameters correctly.\n"
                "7. Keep variable-length paths bounded to a maximum of 3 hops.\n"
                "8. Keep the query read-only and append LIMIT 25.\n"
                "9. Return only the repaired Cypher, without Markdown fences."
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