import json
from typing import Any

from langchain_openai import ChatOpenAI

from src.ai.prompts.templates import SYNTHESIZER_PROMPT
from src.ai.state import RetrievedChunk


def format_vector_context(chunks: list[RetrievedChunk]) -> str:
    """Serialize retrieved 10-K chunks with explicit citation headers."""
    if not chunks:
        return "No 10-K text chunks retrieved."
    blocks = [
        f"[{c['ticker']} - FY{c['fiscal_year']} {c['section']}] (RRF={c['rrf_score']}, via={','.join(c['sources'])})\n{c['text']}"
        for c in chunks
    ]
    return "\n\n---\n\n".join(blocks)


def format_graph_context(records: list[dict[str, Any]], graph_degraded: bool) -> str:
    """Serialize Neo4j graph records into deterministic text for both synthesis and RAGAS evals."""
    if graph_degraded:
        return "Graph traversal unavailable (degraded mode)."
    if not records:
        return "No matching supply-chain graph records found."
    return "\n".join(json.dumps(rec, default=str) for rec in records)


class RiskSynthesizerAgent:
    """Combines hybrid 10-K vector chunks and Neo4j graph paths into an executive risk brief."""

    def __init__(self, llm: ChatOpenAI) -> None:
        self._chain = SYNTHESIZER_PROMPT | llm

    def run(
        self,
        query: str,
        vector_chunks: list[RetrievedChunk],
        graph_records: list[dict[str, Any]],
        graph_degraded: bool,
    ) -> str:
        graph_status = (
            "DEGRADED (Vector-only fallback active)"
            if graph_degraded
            else f"HEALTHY ({len(graph_records)} records retrieved)"
        )
        response = self._chain.invoke(
            {
                "query": query,
                "graph_status": graph_status,
                "vector_context": format_vector_context(vector_chunks),
                "graph_context": format_graph_context(graph_records, graph_degraded),
            }
        )
        return str(response.content)