from typing import Annotated, Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "API"
    database_url: str = "postgresql+asyncpg://app:localdev@localhost:5432/app"
    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://localhost:8080",
    ]
    # ── Main agent model ──
    chat_model_provider: Literal["google", "openai"] = "google"
    chat_model_name: str = ""
    google_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    # ── Guard model (cheap/fast, used for classification) ──
    guard_model_provider: Literal["google", "openai"] | None = None
    guard_model_name: str | None = None

    # ── Embedding model (used for RAG ingestion + retrieval) ──
    embedding_provider: Literal["google", "openai"] = "openai"
    embedding_model_name: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536

    # ── Auth ──
    jwt_secret_key: SecretStr = SecretStr("change-me-in-production")
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24  # 24 hours

    # ── Document upload ──
    max_upload_size_mb: int = 10

    # ── RAG retrieval & reranking ──
    retrieval_top_k: int = 10
    rerank_top_k: int = 5
    rerank_threshold: float = 0.3
    max_expanded_queries: int = 3
    fact_check_mode: str = "lenient"  # "strict" or "lenient"

    # ── Rate limiting ──
    rate_limit_rpm: int = 20  # requests per minute per IP

    redis_url: str = "redis://localhost:6379"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value


settings = Settings()
