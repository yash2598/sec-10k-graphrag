
import json
from typing import Any

from langchain_openai import ChatOpenAI

from src.ai.prompts.templates import SYNTHESIZER_PROMPT
from src.ai.state import RetrievedChunk


# Context budgets: tune these using evaluation results, not guesswork.
MAX_VECTOR_CHUNKS = 8
MAX_CHUNK_CHARACTERS = 1800

MAX_GRAPH_RECORDS = 12
MAX_GRAPH_CONTEXT_CHARACTERS = 6000


def _select_vector_chunks(
    chunks: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """
    Select a bounded set of chunks while preserving issuer coverage.

    The first retrieved chunk for each ticker is prioritized. Remaining
    slots are filled in original retrieval order.
    """
    if len(chunks) <= MAX_VECTOR_CHUNKS:
        return chunks

    selected_indices: set[int] = set()
    seen_tickers: set[str] = set()

    # First, preserve at least one chunk per available issuer.
    for index, chunk in enumerate(chunks):
        ticker = str(chunk["ticker"])

        if ticker not in seen_tickers:
            selected_indices.add(index)
            seen_tickers.add(ticker)

        if len(selected_indices) >= MAX_VECTOR_CHUNKS:
            break

    # Fill remaining slots using the original retrieval ranking.
    for index in range(len(chunks)):
        if len(selected_indices) >= MAX_VECTOR_CHUNKS:
            break
        selected_indices.add(index)

    # Preserve the original retrieval order.
    return [chunks[index] for index in sorted(selected_indices)]


def format_vector_context(chunks: list[RetrievedChunk]) -> str:
    """Serialize bounded 10-K evidence with explicit citation headers."""
    if not chunks:
        return "No 10-K text chunks retrieved."

    selected_chunks = _select_vector_chunks(chunks)
    blocks: list[str] = []

    for chunk in selected_chunks:
        text = str(chunk["text"])
        truncated = len(text) > MAX_CHUNK_CHARACTERS

        if truncated:
            text = text[:MAX_CHUNK_CHARACTERS].rsplit(" ", 1)[0]
            text += " [Excerpt truncated for context budget.]"

        blocks.append(
            f"[{chunk['ticker']} - FY{chunk['fiscal_year']} "
            f"{chunk['section']}] "
            f"(RRF={chunk['rrf_score']}, "
            f"via={','.join(chunk['sources'])})\n{text}"
        )

    omitted_count = len(chunks) - len(selected_chunks)

    context = "\n\n---\n\n".join(blocks)

    if omitted_count:
        context += (
            f"\n\n[{omitted_count} additional retrieved chunks omitted "
            f"to control synthesis context size.]"
        )

    return context


def format_graph_context(
    records: list[dict[str, Any]],
    graph_degraded: bool,
) -> str:
    """
    Serialize bounded Neo4j records.

    Each record remains valid JSON; records are omitted as whole units
    rather than cutting JSON in the middle.
    """
    if graph_degraded:
        return "Graph traversal unavailable (degraded mode)."

    if not records:
        return "No matching supply-chain graph records found."

    blocks: list[str] = []
    current_length = 0
    omitted_count = 0

    for record in records:
        if len(blocks) >= MAX_GRAPH_RECORDS:
            omitted_count += 1
            continue

        serialized = json.dumps(
            record,
            default=str,
            separators=(",", ":"),
        )

        additional_length = len(serialized) + (1 if blocks else 0)

        if current_length + additional_length > MAX_GRAPH_CONTEXT_CHARACTERS:
            omitted_count += 1
            continue

        blocks.append(serialized)
        current_length += additional_length

    context = "\n".join(blocks)

    if omitted_count:
        context += (
            f"\n[{omitted_count} additional graph records omitted "
            f"to control synthesis context size.]"
        )

    return context or "Graph records exceeded the synthesis context budget."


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
        
        # Avoid an LLM call when retrieval returned no supporting evidence.
        if not vector_chunks and not graph_records:
            if graph_degraded:
                return (
                    "I couldn't retrieve supporting filing excerpts, and graph "
                    "traversal was unavailable. I can't provide a filing-grounded "
                    "risk assessment without evidence."
                )

            return (
                "I couldn't find supporting evidence in the indexed SEC filings "
                "or supply-chain graph for this query. I can't provide a "
                "filing-grounded risk assessment without evidence."
            )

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
                "graph_context": format_graph_context(
                    graph_records,
                    graph_degraded,
                ),
            }
        )

        return str(response.content)
