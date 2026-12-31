from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_url: str = "postgresql://memory:memory@localhost:5432/memory"
    llm_provider: Literal["ollama", "openai"] = "ollama"
    embedding_provider: Literal["ollama", "openai"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: SecretStr | None = None
    llm_model: str = "qwen2.5-coder:7b"
    embedding_model: str = "nomic-embed-text"
    embedding_dimensions: int = Field(default=768, gt=0)
    llm_timeout_seconds: float = Field(default=120, gt=0)
    embedding_timeout_seconds: float = Field(default=60, gt=0)

    @field_validator("ollama_base_url", "openai_base_url")
    @classmethod
    def remove_trailing_slash(cls, value: str) -> str:
        return value.rstrip("/")

    @field_validator("embedding_dimensions")
    @classmethod
    def match_postgres_vector_column(cls, value: int) -> int:
        if value != 768:
            raise ValueError("the current PostgreSQL schema requires 768 embedding dimensions")
        return value
