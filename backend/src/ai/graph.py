from typing import Any

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph

from src.ai.agents.synthesizer import RiskSynthesizerAgent
from src.ai.agents.traverser import GraphTraverserAgent
from src.ai.state import GraphState
from src.ai.tools.neo4j_db import Neo4jReadClient
from src.ai.tools.vector_db import FlashRankReranker, HybridRetriever
from src.core.config import Settings
from src.core.enums import GraphNode

def build_risk_graph(
    neo4j_client: Neo4jReadClient,
    settings: Settings,
    retriever: HybridRetriever | None = None,
    traverser: GraphTraverserAgent | None = None,
    synthesizer: RiskSynthesizerAgent | None = None,
) -> Any:
    """
    Build a strictly diamond-shaped LangGraph workflow:
        START ─► vector_retriever ──┐
              └─► graph_traverser ──┴─► synthesizer ─► END

    Accepts optional injected components so deterministic unit tests can run
    without live OpenAI or Neo4j credentials.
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
            min_vector_score=settings.min_vector_score,
            reranker=reranker,
            rerank_candidates=settings.rerank_candidates,
        )

    if traverser is None or synthesizer is None:
        llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0.0,
            api_key=settings.openai_api_key,  # type: ignore[arg-type]
            timeout=30,
            max_retries=1,
        )
        traverser = traverser or GraphTraverserAgent(neo4j_client=neo4j_client, llm=llm)
        synthesizer = synthesizer or RiskSynthesizerAgent(llm=llm)

    def vector_node(state: GraphState) -> dict[str, Any]:
        chunks = retriever.search(
            query=state["query"],
            tickers=state.get("tickers"),
            fiscal_year=state.get("fiscal_year"),
        )
        return {"vector_chunks": chunks}

    def graph_node(state: GraphState) -> dict[str, Any]:
        return traverser.run(
            query=state["query"],
            tickers=state.get("tickers"),
            fiscal_year=state.get("fiscal_year"),
        )

    def synthesizer_node(state: GraphState) -> dict[str, Any]:
        brief = synthesizer.run(
            query=state["query"],
            vector_chunks=state.get("vector_chunks", []),
            graph_records=state.get("graph_records", []),
            graph_degraded=state.get("graph_degraded", False),
        )
        return {"synthesis": brief}

    builder = StateGraph(GraphState)
    builder.add_node(GraphNode.VECTOR_RETRIEVER, vector_node)
    builder.add_node(GraphNode.GRAPH_TRAVERSER, graph_node)
    builder.add_node(GraphNode.SYNTHESIZER, synthesizer_node)

    # Parallel hybrid fan-out & single-execution fan-in barrier
    builder.add_edge(START, GraphNode.VECTOR_RETRIEVER)
    builder.add_edge(START, GraphNode.GRAPH_TRAVERSER)
    builder.add_edge([GraphNode.VECTOR_RETRIEVER, GraphNode.GRAPH_TRAVERSER], GraphNode.SYNTHESIZER)
    builder.add_edge(GraphNode.SYNTHESIZER, END)

    return builder.compile()