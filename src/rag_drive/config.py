"""Settings, read from environment variables or a .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Where PDFs come from
    source: Literal["drive", "local"] = "drive"
    drive_folder_id: str = ""
    google_credentials_file: Path = Path("secrets/service_account.json")
    # Alternative to the file: the whole key JSON on one line (takes precedence).
    google_service_account_json: SecretStr | None = None
    local_inbox: Path = Path("inbox")
    sync_interval_seconds: int = 60

    # Storage
    database_url: str = "postgresql://rag:rag@localhost:5434/rag"

    # Chunking
    chunk_tokens: int = 350
    chunk_overlap: int = 60
    fts_language: str = "french"

    # Embeddings
    embedding_backend: Literal["openai", "local"] = "openai"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dimensions: int | None = None  # shorten vectors (text-embedding-3 only)
    local_embedding_model: str = "intfloat/multilingual-e5-small"

    # Retrieval
    top_k: int = 6

    # Private spaces (visitors' uploads)
    share_drive_documents: bool = True  # Drive documents are visible to every space as examples
    max_upload_mb: int = 20
    max_upload_pages: int = 100
    max_documents_per_space: int = 5
    upload_ttl_hours: int = 24
    questions_per_hour: int = 30  # per space
    uploads_per_hour: int = 10  # per space
    # Caps for the whole app, since anyone can open a new space: they bound the OpenAI bill.
    total_questions_per_hour: int = 300
    total_uploads_per_hour: int = 60

    # Answers
    llm_backend: Literal["openai", "anthropic", "vertex"] = "openai"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-5-mini"
    openai_reasoning_effort: str | None = None  # e.g. "low" for faster answers on reasoning models
    anthropic_api_key: SecretStr | None = None
    claude_model: str = "claude-opus-5-5"
    claude_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_tokens: int = 16000
    vertex_project_id: str = ""
    vertex_region: str = "global"

    @property
    def answer_model(self) -> str:
        return self.openai_model if self.llm_backend == "openai" else self.claude_model


@lru_cache
def get_settings() -> Settings:
    return Settings()


def secret(value: SecretStr | None) -> str | None:
    return value.get_secret_value() if value else None
