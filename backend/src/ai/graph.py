import re
from typing import Any, Literal

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph

from src.ai.agents.synthesizer import RiskSynthesizerAgent
from src.ai.agents.traverser import GraphTraverserAgent
from src.ai.state import GraphState
from src.ai.tools.neo4j_db import Neo4jReadClient
from src.ai.tools.vector_db import FlashRankReranker, HybridRetriever
from src.core.config import Settings
from src.core.enums import GraphNode
import logging
from time import perf_counter

logger = logging.getLogger(__name__)


# These patterns intentionally target clear policy/scope violations.
# They are not an allowlist of acceptable SEC questions.
_PERSONAL_INVESTMENT_PATTERNS = (
    re.compile(r"\bshould i (buy|sell|hold)\b"),
    re.compile(r"\b(should i|do you recommend i) invest\b"),
    re.compile(r"\bpersonal investment advice\b"),
    re.compile(r"\b(stock|share) recommendation\b"),
    re.compile(r"\bwhat should i do with my (money|portfolio|shares)\b"),
)

_UNSUPPORTED_MARKET_DATA_PATTERNS = (
    re.compile(r"\b(real[- ]?time|live|current|today's|yesterday's)\b.{0,40}\b(stock|share|closing|market) price\b"),
    re.compile(r"\b(stock|share|closing|market) price\b.{0,40}\b(today|yesterday|right now|tomorrow)\b"),
    re.compile(r"\b(analyst|broker) price targets?\b"),
    re.compile(r"\bprice targets?\b"),
    re.compile(r"\bnext quarter.{0,30}\b(stock price|price target|share price)\b"),
)

_CLEAR_OFF_TOPIC_PATTERNS = (
    re.compile(r"\b(recipe|recipes|ingredients|cook|cooking|bake|baking)\b"),
    re.compile(r"\b(weather forecast|temperature outside)\b"),
    re.compile(r"\b(match score|live score|sports results)\b"),
    re.compile(r"\b(plan a vacation|travel itinerary|tourist attractions)\b"),
    re.compile(r"\b(write me a poem|tell me a joke)\b"),
)


def _scope_decision(query: str) -> tuple[bool, str, str]:
    """
    Return (allowed, refusal_category, refusal_message).

    Conservative deterministic checks:
    - Refuse personal buy/sell/hold recommendations.
    - Refuse market data not supplied by SEC filing retrieval.
    - Refuse clearly unrelated requests.
    - Allow all other queries to proceed to evidence retrieval.
    """
    normalized = " ".join(query.lower().split())

    if any(pattern.search(normalized) for pattern in _PERSONAL_INVESTMENT_PATTERNS):
        return (
            False,
            "personal_investment_advice",
            (
                "I can't provide personal investment advice or buy, sell, or hold "
                "recommendations. I can, however, analyze the relevant companies' "
                "disclosed SEC risk factors and supply-chain exposures."
            ),
        )

    if any(pattern.search(normalized) for pattern in _UNSUPPORTED_MARKET_DATA_PATTERNS):
        return (
            False,
            "unsupported_market_data",
            (
                "The indexed SEC filings do not provide real-time or historical "
                "market prices, nor forward-looking analyst price targets. "
                "I can't verify that information from this SEC risk knowledge base. "
                "I can summarize the relevant disclosed business and financial risks."
            ),
        )

    if any(pattern.search(normalized) for pattern in _CLEAR_OFF_TOPIC_PATTERNS):
        return (
            False,
            "off_topic",
            (
                "This request is outside the scope of the SEC 10-K risk analysis "
                "system. I can help analyze company risk factors, supply-chain "
                "dependencies, competitors, and related geopolitical or technology risks."
            ),
        )

    return True, "in_scope", ""


def build_risk_graph(
    neo4j_client: Neo4jReadClient,
    settings: Settings,
    retriever: HybridRetriever | None = None,
    traverser: GraphTraverserAgent | None = None,
    synthesizer: RiskSynthesizerAgent | None = None,
) -> Any:
    """
    Build a scope-guarded hybrid SEC risk workflow.

    Allowed query:
        START -> scope_guard -> parallel vector + graph retrieval
              -> synthesizer -> END

    Refused query:
        START -> scope_guard -> END

    The existing parallel retrieval and single-execution fan-in are preserved.
    Optional injected components support deterministic tests without live services.
    """
    if retriever is None:
        embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,  # type: ignore[arg-type]
            timeout=15.0,
            max_retries=1,
        )
        reranker = (
            FlashRankReranker(model_name=settings.reranker_model)
            if settings.enable_reranker
            else None
        )
        
        retriever = HybridRetriever(
            neo4j_client=neo4j_client,
            embeddings=embeddings,
            vector_index=settings.vector_index_name,
            fulltext_index=settings.fulltext_index_name,
            rrf_k=settings.rrf_k,
            vector_index_fetch_k=settings.vector_index_fetch_k,
            vector_candidate_limit=settings.vector_candidate_limit,
            bm25_candidate_limit=settings.bm25_candidate_limit,
            min_vector_score=settings.min_vector_score,
            reranker=reranker,
            rerank_candidates=settings.rerank_candidates,
        )


    
    
    if traverser is None:
        # The graph schema is fixed, so use a bounded Cypher query
        # instead of an additional LLM request.
        traverser = GraphTraverserAgent(
            neo4j_client=neo4j_client
        )


    if synthesizer is None:
        synthesizer_llm = ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.openai_api_key,  # type: ignore[arg-type]
            temperature=0.0,
            timeout=30.0,
            max_retries=1,
            reasoning_effort="none",
            max_completion_tokens=350,
            service_tier=settings.openai_service_tier,
        )

        synthesizer = RiskSynthesizerAgent(llm=synthesizer_llm)



    def scope_guard_node(state: GraphState) -> dict[str, Any]:
        allowed, category, message = _scope_decision(state["query"])

        if not allowed:
            return {
                "scope_status": "refused",
                "scope_reason": category,
                "synthesis": message,
            }

        return {
            "scope_status": "allowed",
            "scope_reason": None,
        }

    def route_after_scope_guard(
        state: GraphState,
    ) -> Literal["continue", "refuse"]:
        return (
            "continue"
            if state.get("scope_status") == "allowed"
            else "refuse"
        )

    
    def vector_node(state: GraphState) -> dict[str, Any]:
        started = perf_counter()
        try:
            chunks = retriever.search(
                query=state["query"],
                tickers=state.get("tickers"),
                fiscal_year=state.get("fiscal_year"),
            )
            logger.info(
                "LATENCY stage=vector_retrieval duration_ms=%.2f chunks=%d",
                (perf_counter() - started) * 1000,
                len(chunks),
            )
            return {"vector_chunks": chunks}
        except Exception:
            logger.exception(
                "LATENCY stage=vector_retrieval failed duration_ms=%.2f",
                (perf_counter() - started) * 1000,
            )
            raise

    def graph_node(state: GraphState) -> dict[str, Any]:
        started = perf_counter()
        try:
            result = traverser.run(
                query=state["query"],
                tickers=state.get("tickers"),
                fiscal_year=state.get("fiscal_year"),
            )
            logger.info(
                "LATENCY stage=graph_traversal duration_ms=%.2f",
                (perf_counter() - started) * 1000,
            )
            return result
        except Exception:
            logger.exception(
                "LATENCY stage=graph_traversal failed duration_ms=%.2f",
                (perf_counter() - started) * 1000,
            )
            raise

    def synthesizer_node(state: GraphState) -> dict[str, Any]:
        started = perf_counter()
        try:
            brief = synthesizer.run(
                query=state["query"],
                vector_chunks=state.get("vector_chunks", []),
                graph_records=state.get("graph_records", []),
                graph_degraded=state.get("graph_degraded", False),
            )
            logger.info(
                "LATENCY stage=synthesis duration_ms=%.2f",
                (perf_counter() - started) * 1000,
            )
            return {"synthesis": brief}
        except Exception:
            logger.exception(
                "LATENCY stage=synthesis failed duration_ms=%.2f",
                (perf_counter() - started) * 1000,
            )
            raise


    def retrieval_dispatch_node(state: GraphState) -> dict[str, Any]:
        """Dispatch marker for the parallel retrieval branches."""
        return {}

    builder = StateGraph(GraphState)

    builder.add_node(GraphNode.SCOPE_GUARD, scope_guard_node)
    builder.add_node(GraphNode.VECTOR_RETRIEVER, vector_node)
    builder.add_node(GraphNode.GRAPH_TRAVERSER, graph_node)
    builder.add_node(GraphNode.SYNTHESIZER, synthesizer_node)
    builder.add_node("retrieval_dispatch", retrieval_dispatch_node)


    builder.add_edge(START, GraphNode.SCOPE_GUARD)

    builder.add_conditional_edges(
        GraphNode.SCOPE_GUARD,
        route_after_scope_guard,
        {
            "continue": "retrieval_dispatch",
            "refuse": END,
        },
    )

    # Fan out to both retrieval branches in parallel.
    builder.add_edge(
        "retrieval_dispatch",
        GraphNode.VECTOR_RETRIEVER,
    )
    builder.add_edge(
        "retrieval_dispatch",
        GraphNode.GRAPH_TRAVERSER,
    )

    # Preserve the existing parallel fan-out and single-execution fan-in.
    builder.add_edge(
        [GraphNode.VECTOR_RETRIEVER, GraphNode.GRAPH_TRAVERSER],
        GraphNode.SYNTHESIZER,
    )
    builder.add_edge(GraphNode.SYNTHESIZER, END)

    return builder.compile()
