from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VERIGRAPH_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    documents_dir: Path = Path("data/documents")
    database_path: Path | None = None

    llm_provider: str = "local"
    llm_api_key: SecretStr | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4.1-mini"
    llm_timeout_seconds: float = 60

    embedding_provider: str = "local"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 384

    reranker_provider: str = "local"
    cohere_api_key: SecretStr | None = None
    cohere_rerank_model: str = "rerank-v3.5"

    graph_backend: str = "sqlite"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("verigraph-dev")

    chunk_min_chars: int = 180
    chunk_max_chars: int = 1100
    chunk_similarity_percentile: int = 35
    retrieval_candidates: int = 12
    retrieval_top_k: int = 5
    dense_weight: float = 0.55
    verification_threshold: float = 0.30
    max_revision_loops: int = Field(default=1, ge=0, le=3)

    @property
    def db_path(self) -> Path:
        return self.database_path or self.data_dir / "verigraph.db"

    @model_validator(mode="after")
    def validate_providers(self) -> "Settings":
        if self.llm_provider == "openai" and not self.llm_api_key:
            raise ValueError("VERIGRAPH_LLM_API_KEY é obrigatória com LLM OpenAI")
        if self.embedding_provider == "openai" and not self.llm_api_key:
            raise ValueError("VERIGRAPH_LLM_API_KEY é obrigatória com embeddings OpenAI")
        if self.reranker_provider == "cohere" and not self.cohere_api_key:
            raise ValueError("VERIGRAPH_COHERE_API_KEY é obrigatória com reranker Cohere")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
