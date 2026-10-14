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

    # ── Rate limiting ──
    rate_limit_rpm: int = 20  # requests per minute per IP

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
