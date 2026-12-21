
import logging
from typing import Any

from langchain_openai import ChatOpenAI
from neo4j.exceptions import Neo4jError
from pydantic import BaseModel, Field

from src.ai.prompts.templates import CYPHER_GENERATION_PROMPT, CYPHER_REPAIR_PROMPT
from src.ai.tools.neo4j_db import CypherSecurityError, Neo4jReadClient

logger = logging.getLogger(__name__)

# Only errors that indicate a potentially correctable Cypher statement
# should trigger another LLM call.
_REPAIRABLE_NEO4J_ERROR_CODES = frozenset(
    {
        "Neo.ClientError.Statement.SyntaxError",
        "Neo.ClientError.Statement.SemanticError",
        "Neo.ClientError.Statement.TypeError",
    }
)


class GeneratedCypher(BaseModel):
    """Structured LLM output containing a read-only Cypher statement."""

    cypher: str = Field(
        ...,
        min_length=1,
        description="One valid read-only Neo4j Cypher statement without Markdown fences.",
    )
    reasoning: str = Field(
        ...,
        description="Brief explanation of the graph traversal path.",
    )


class GraphTraverserAgent:
    """
    Generates and executes bounded, read-only Cypher.

    Performs at most one repair for explicitly classified Cypher errors.
    Does not retry security violations, LLM failures, or transient database
    failures. Returns graceful degradation when graph retrieval fails.
    """

    def __init__(
        self,
        neo4j_client: Neo4jReadClient,
        llm: ChatOpenAI,
        max_retries: int = 1,
    ) -> None:
        if max_retries not in (0, 1):
            raise ValueError("max_retries must be 0 or 1.")

        self._neo4j = neo4j_client
        self._max_retries = max_retries

        structured_llm = llm.with_structured_output(GeneratedCypher)
        self._gen_chain = CYPHER_GENERATION_PROMPT | structured_llm
        self._repair_chain = CYPHER_REPAIR_PROMPT | structured_llm

    @staticmethod
    def _is_repairable_error(exc: Exception) -> bool:
        """Return True only for known Neo4j statement errors."""
        return (
            isinstance(exc, Neo4jError)
            and getattr(exc, "code", None) in _REPAIRABLE_NEO4J_ERROR_CODES
        )

    @staticmethod
    def _degraded_result(
        cypher: str,
        error: str,
        retry_count: int,
    ) -> dict[str, Any]:
        """Return a consistent response when graph retrieval is unavailable."""
        return {
            "cypher_query": cypher,
            "cypher_error": error,
            "retry_count": retry_count,
            "graph_records": [],
            "graph_degraded": True,
        }

    def run(
        self,
        query: str,
        tickers: list[str] | None = None,
        fiscal_year: int | None = None,
    ) -> dict[str, Any]:
        normalized_tickers = sorted(
            {
                ticker.strip().upper()
                for ticker in (tickers or [])
                if ticker and ticker.strip()
            }
        )

        params: dict[str, Any] = {
            "tickers": normalized_tickers,
            "fiscal_year": fiscal_year,
        }

        # Stage 1: Generate Cypher. Do not retry an LLM/API failure here.
        try:
            generated = self._gen_chain.invoke(
                {
                    "query": query,
                    "tickers": normalized_tickers,
                    "fiscal_year": fiscal_year,
                }
            )

            if not isinstance(generated, GeneratedCypher):
                raise TypeError(
                    "Cypher generation returned an unexpected output type."
                )

            cypher = generated.cypher.strip()

        except Exception as exc:
            logger.exception("Cypher generation failed.")
            return self._degraded_result(
                cypher="",
                error=f"Cypher generation failed: {type(exc).__name__}",
                retry_count=0,
            )

        # Stage 2: Execute once, with at most one selective repair.
        repair_count = 0

        while True:
            try:
                records = self._neo4j.run_read(cypher, params)

                return {
                    "cypher_query": cypher,
                    "cypher_error": None,
                    "retry_count": repair_count,
                    "graph_records": records,
                    "graph_degraded": False,
                }

            except CypherSecurityError as exc:
                # Never ask an LLM to work around a security rejection.
                logger.warning("Generated Cypher rejected by security guardrails: %s", exc)
                return self._degraded_result(
                    cypher=cypher,
                    error=f"Cypher security validation failed: {exc}",
                    retry_count=repair_count,
                )

            except Neo4jError as exc:
                error_code = getattr(exc, "code", None)

                should_repair = (
                    self._is_repairable_error(exc)
                    and repair_count < self._max_retries
                )

                if not should_repair:
                    logger.warning(
                        "Graph query failed; no repair attempted (code=%s).",
                        error_code,
                    )
                    return self._degraded_result(
                        cypher=cypher,
                        error=f"Neo4j query failed: {error_code or type(exc).__name__}",
                        retry_count=repair_count,
                    )

                repair_count += 1
                logger.warning(
                    "Cypher statement error (code=%s). Attempting repair %d/%d.",
                    error_code,
                    repair_count,
                    self._max_retries,
                )

                try:
                    repaired = self._repair_chain.invoke(
                        {
                            "query": query,
                            "failed_cypher": cypher,
                            "error_message": str(exc),
                        }
                    )

                    if not isinstance(repaired, GeneratedCypher):
                        raise TypeError(
                            "Cypher repair returned an unexpected output type."
                        )

                    cypher = repaired.cypher.strip()

                except Exception as repair_exc:
                    logger.exception("Cypher repair failed.")
                    return self._degraded_result(
                        cypher=cypher,
                        error=f"Cypher repair failed: {type(repair_exc).__name__}",
                        retry_count=repair_count,
                    )

            except Exception as exc:
                # Driver/network/runtime failures are not fixed by rewriting Cypher.
                logger.exception(
                    "Unexpected graph traversal failure (%s).",
                    type(exc).__name__,
                )
                return self._degraded_result(
                    cypher=cypher,
                    error=f"Graph traversal failed: {type(exc).__name__}",
                    retry_count=repair_count,
                )
