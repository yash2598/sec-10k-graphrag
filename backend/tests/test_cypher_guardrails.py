# backend/tests/test_cypher_guardrails.py
import pytest
from src.ai.tools.neo4j_db import CypherSecurityError, sanitize_cypher
from src.ai.agents.traverser import GRAPH_TRAVERSAL_CYPHER


@pytest.mark.parametrize(
    "unsafe_query",
    [
        "",
        "   ",
        "MATCH (n) DETACH DELETE n",
        "MATCH (c:Company) /* comment */ SET c.ticker = 'EVIL'",
        "MATCH (c:Company) // inline comment\nREMOVE c.name",
        "MERGE (c:Company {ticker: 'NVDA'}) RETURN c",
        "LOAD CSV FROM 'http://evil.com/data.csv' AS row RETURN row",
        "CALL dbms.components() YIELD name RETURN name",
        "CALL apoc.export.json.all('out.json', {})",
        "CALL { MATCH (n) RETURN n } RETURN n",
        "MATCH (a)-[*]-(b) RETURN a, b",
        "MATCH (a)-[*1..5]-(b) RETURN a, b",
        "MATCH (a)-[*2..]-(b) RETURN a, b",
    ],
)
def test_sanitize_cypher_blocks_unsafe_queries(unsafe_query: str) -> None:
    with pytest.raises(CypherSecurityError):
        sanitize_cypher(unsafe_query)


@pytest.mark.parametrize(
    "safe_query",
    [
        "MATCH (c:Company {ticker: $t})-[:SUPPLIED_BY*1..3]->(s:Supplier) RETURN c, s",
        "CALL db.index.vector.queryNodes('sec_10k_chunks', 50, $emb) YIELD node, score RETURN node, score",
        "CALL db.index.fulltext.queryNodes('sec_10k_ft', $q) YIELD node, score RETURN node, score",
    ],
)
def test_sanitize_cypher_allows_safe_read_queries(safe_query: str) -> None:
    assert sanitize_cypher(safe_query) == safe_query

def test_deterministic_graph_query_passes_read_only_guardrails() -> None:
    assert sanitize_cypher(GRAPH_TRAVERSAL_CYPHER) == GRAPH_TRAVERSAL_CYPHER