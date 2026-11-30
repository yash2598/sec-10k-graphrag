import re
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class JudgeScores(BaseModel):
    """Structured G-Eval / RAGAS-aligned judge scores (0.0 to 1.0)."""

    faithfulness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Fraction of claims in the answer strictly supported by the retrieved context.",
    )
    answer_relevancy: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="How directly and completely the answer addresses the analyst's query.",
    )
    multi_hop_completeness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Accuracy of first-order vs. second-order supply-chain reasoning against the reference answer.",
    )
    rationale: str = Field(..., description="Concise 1-2 sentence justification for the scores.")


_JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a strict Financial AI Evaluation Judge.\n"
                "Grade the model's SEC 10-K Risk Brief against the retrieved evidence and reference answer.\n"
                "Scoring rubric (0.0 to 1.0):\n"
                "- faithfulness: 1.0 if EVERY claim is grounded in the retrieved context; penalize any hallucinated supplier or figure.\n"
                "- answer_relevancy: 1.0 if the response directly answers the analyst query without fluff.\n"
                "- multi_hop_completeness: 1.0 if all key first-order and second-order links from the reference answer are captured."
            ),
        ),
        (
            "human",
            (
                "Query:\n{query}\n\n"
                "Reference Answer:\n{reference_answer}\n\n"
                "Retrieved Hybrid Evidence (10-K Chunks + Neo4j Graph):\n{hybrid_context}\n\n"
                "Model Synthesis:\n{synthesis}"
            ),
        ),
    ]
)


def compute_entity_recall(synthesis: str, expected_entities: list[str]) -> float:
    """Deterministic fraction of expected entities mentioned in the final synthesis."""
    if not expected_entities:
        return 1.0
    lowered = synthesis.lower()
    hits = sum(1 for ent in expected_entities if ent.lower() in lowered)
    return round(hits / len(expected_entities), 4)


def compute_citation_accuracy(synthesis: str, expected_citations: list[str]) -> float:
    """Deterministic check that expected ticker citations appear in bracketed format (e.g. [NVDA...])."""
    if not expected_citations:
        return 1.0
    bracket_blocks = " ".join(re.findall(r"\[[^\]]+\]", synthesis)).upper()
    hits = sum(1 for ticker in expected_citations if ticker.upper() in bracket_blocks)
    return round(hits / len(expected_citations), 4)


class HybridRiskJudge:
    """Structured LLM judge evaluating Faithfulness, Answer Relevancy, and Multi-Hop Completeness."""

    def __init__(self, llm: ChatOpenAI) -> None:
        self._chain = _JUDGE_PROMPT | llm.with_structured_output(JudgeScores)

    def score(
        self,
        query: str,
        reference_answer: str,
        hybrid_context: str,
        synthesis: str,
    ) -> JudgeScores:
        result = self._chain.invoke(
            {
                "query": query,
                "reference_answer": reference_answer,
                "hybrid_context": hybrid_context,
                "synthesis": synthesis,
            }
        )
        assert isinstance(result, JudgeScores)
        return result


def check_quality_gates(
    summary: dict[str, Any],
    min_faithfulness: float = 0.85,
    min_entity_recall: float = 0.80,
    max_degradation_rate: float = 0.25,
) -> list[str]:
    """Return a list of violated CI quality gates (empty list = PASS)."""
    failures: list[str] = []
    if summary["avg_faithfulness"] < min_faithfulness:
        failures.append(
            f"Faithfulness {summary['avg_faithfulness']:.2f} < threshold {min_faithfulness:.2f}"
        )
    if summary["avg_entity_recall"] < min_entity_recall:
        failures.append(
            f"Entity Recall {summary['avg_entity_recall']:.2f} < threshold {min_entity_recall:.2f}"
        )
    if summary["graph_degradation_rate"] > max_degradation_rate:
        failures.append(
            f"Graph Degradation Rate {summary['graph_degradation_rate']:.2f} > max {max_degradation_rate:.2f}"
        )
    return failures