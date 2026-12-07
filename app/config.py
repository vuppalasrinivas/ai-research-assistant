"""Application settings loaded from environment variables and ``.env``.

All tunables live here so the rest of the code never reads ``os.environ``
directly. AWS credentials for Bedrock are explicit fields so they take
precedence over any ``AWS_PROFILE`` in the shell. Other provider keys
(``ANTHROPIC_API_KEY``, ``OPENAI_API_KEY`` ...) are not modelled:
:func:`get_settings` loads ``.env`` into the process environment so the
LangChain provider packages pick them up themselves.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- App ---------------------------------------------------------------
    app_name: str = "AI Research Assistant"
    log_level: str = "INFO"

    # --- LLM ---------------------------------------------------------------
    llm_provider: str = Field(
        default="bedrock_converse",
        description="Any provider supported by langchain's init_chat_model "
        "(bedrock_converse, anthropic, openai, ollama, ...).",
    )
    llm_model: str = Field(
        default="us.anthropic.claude-sonnet-5",
        description="Model or Bedrock inference-profile id.",
    )
    llm_temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Leave unset for current Claude models: they reject sampling parameters.",
    )
    llm_max_tokens: int = Field(default=16000, gt=0)
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None,
        description="Claude effort level (thinking depth and token spend); unset = model default.",
    )
    llm_timeout_seconds: float = Field(default=120.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0)

    # --- Embeddings --------------------------------------------------------
    embedding_provider: str = Field(
        default="bedrock",
        description="Any provider supported by langchain's init_embeddings "
        "(bedrock, openai, ollama, huggingface, cohere, ...).",
    )
    embedding_model: str = "amazon.titan-embed-text-v2:0"

    # --- AWS (Bedrock) -------------------------------------------------------
    aws_region: str = "us-east-1"
    aws_access_key_id: SecretStr | None = Field(
        default=None, description="Unset = boto3's default credential chain."
    )
    aws_secret_access_key: SecretStr | None = None

    # --- Storage -----------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    max_upload_mb: float = Field(default=20.0, gt=0)

    # --- Ingestion ---------------------------------------------------------
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)

    # --- Agent -------------------------------------------------------------
    retrieval_k: int = Field(default=4, gt=0, description="Chunks fetched per retrieval.")
    summary_k: int = Field(default=12, gt=0, description="Chunks fetched for summaries.")
    max_query_rewrites: int = Field(default=2, ge=0)
    history_messages: int = Field(
        default=10, ge=0, description="Past conversation messages sent to the LLM."
    )

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        value = value.upper()
        if value not in logging.getLevelNamesMapping():
            raise ValueError(f"Unknown log level: {value}")
        return value

    @model_validator(mode="after")
    def _check_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

    @property
    def uploads_dir(self) -> Path:
        """Directory where the original uploaded files are kept."""
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        """Directory holding the persisted FAISS index and document manifest."""
        return self.data_dir / "faiss_index"

    @property
    def max_upload_bytes(self) -> int:
        """Upload size limit in bytes."""
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache
def get_settings() -> Settings:
    """Return the cached settings, loading ``.env`` into the environment first."""
    load_dotenv(override=False)
    return Settings()


def configure_logging(level: str) -> None:
    """Configure root logging once for the whole application."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )
    # Third-party HTTP clients are noisy at INFO.
    for noisy in ("httpx", "httpcore", "openai", "faiss", "botocore", "boto3", "urllib3"):
        logging.getLogger(noisy).setLevel(max(logging.WARNING, logging.getLevelName(level)))
