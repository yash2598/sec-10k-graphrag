from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, fail-fast runtime configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application metadata
    app_name: str = "SEC 10-K Multi-Agent GraphRAG"
    log_level: str = "INFO"

    # Neo4j connection (dedicated read-only credentials for runtime inference)
    neo4j_uri: str = Field(..., description="Neo4j Bolt or AuraDB URI")
    neo4j_read_user: str = Field(..., description="Dedicated read-only Neo4j user")
    neo4j_read_password: str = Field(..., description="Password for read-only user")
    neo4j_database: str = "neo4j"
    neo4j_max_pool_size: int = Field(default=100, ge=10, le=500)
    neo4j_query_timeout_s: float = Field(default=5.0, gt=0.5, le=30.0)

    # LLM, Embedding & Hybrid Retrieval parameters
    openai_api_key: str = Field(..., description="OpenAI API key")
    embedding_model: str = "text-embedding-3-small"
    llm_model: str = "gpt-4o-mini"
    rrf_k: int = Field(default=60, ge=1)
    min_vector_score: float = Field(default=0.35, ge=0.0, le=1.0, alias="MIN_VECTOR_SCORE")
    vector_index_name: str = "sec_10k_chunks"
    fulltext_index_name: str = "sec_10k_ft"

    enable_reranker: bool = Field(default=False, alias="ENABLE_RERANKER")
    reranker_model: str = Field(
        default="ms-marco-TinyBERT-L-2-v2",
        alias="RERANKER_MODEL",
    )
    rerank_candidates: int = Field(
        default=15,
        ge=5,
        le=50,
        alias="RERANK_CANDIDATES",
    )


@lru_cache
def get_settings() -> Settings:
    """Singleton accessor so .env is parsed once per process."""
    return Settings() # type: ignore[call-arg]