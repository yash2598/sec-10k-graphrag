import logging
from typing import Any

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from src.ai.prompts.templates import CYPHER_GENERATION_PROMPT, CYPHER_REPAIR_PROMPT
from src.ai.tools.neo4j_db import Neo4jReadClient

logger = logging.getLogger(__name__)


class GeneratedCypher(BaseModel):
    """Structured LLM output ensuring clean Cypher without markdown code fences."""

    cypher: str = Field(..., description="Valid read-only Neo4j Cypher query without ``` markdown fences.")
    reasoning: str = Field(..., description="Brief 1-sentence explanation of the graph traversal path.")


class GraphTraverserAgent:
    """
    Translates natural-language risk queries into bounded read-only Cypher,
    executes against Neo4jReadClient, performs a 1-shot self-healing repair on error,
    and degrades gracefully (`graph_degraded=True`) if traversal still fails.
    """

    def __init__(
        self,
        neo4j_client: Neo4jReadClient,
        llm: ChatOpenAI,
        max_retries: int = 1,
    ) -> None:
        self._neo4j = neo4j_client
        self._max_retries = max_retries
        self._gen_chain = CYPHER_GENERATION_PROMPT | llm.with_structured_output(GeneratedCypher)
        self._repair_chain = CYPHER_REPAIR_PROMPT | llm.with_structured_output(GeneratedCypher)

    def run(
        self,
        query: str,
        tickers: list[str] | None = None,
        fiscal_year: int | None = None,
    ) -> dict[str, Any]:
        normalized_tickers = [t.upper() for t in (tickers or []) if t.strip()]
        params: dict[str, Any] = {
            "tickers": normalized_tickers,
            "fiscal_year": fiscal_year,
        }

        cypher = ""
        last_error: str | None = None

        for attempt in range(self._max_retries + 1):
            try:
                if attempt == 0:
                    generated = self._gen_chain.invoke(
                        {
                            "query": query,
                            "tickers": normalized_tickers,
                            "fiscal_year": fiscal_year,
                        }
                    )
                else:
                    logger.info("Attempting 1-shot Cypher repair (attempt %d)...", attempt)
                    generated = self._repair_chain.invoke(
                        {
                            "query": query,
                            "failed_cypher": cypher,
                            "error_message": last_error or "Unknown execution error",
                        }
                    )

                assert isinstance(generated, GeneratedCypher)
                cypher = generated.cypher.strip()

                # Executes through sanitize_cypher + RoutingControl.READ + 5.0s timeout
                records = self._neo4j.run_read(cypher, params)
                return {
                    "cypher_query": cypher,
                    "cypher_error": None,
                    "retry_count": attempt,
                    "graph_records": records,
                    "graph_degraded": False,
                }
            except Exception as exc:
                last_error = str(exc)
                logger.warning("Graph traversal attempt %d failed: %s", attempt + 1, last_error)

        # Graceful degradation: return empty graph records instead of crashing the API
        return {
            "cypher_query": cypher,
            "cypher_error": last_error,
            "retry_count": self._max_retries,
            "graph_records": [],
            "graph_degraded": True,
        }