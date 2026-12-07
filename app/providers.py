"""Factories for the configured chat model and embedding model.

The default setup is Claude Sonnet on **AWS Bedrock** (``ChatBedrockConverse``)
with Amazon Titan embeddings, both from ``langchain-aws``. Everything still goes
through LangChain's provider-agnostic initialisers, so switching provider is a
``.env`` change plus installing the matching integration package
(``langchain-anthropic``, ``langchain-openai``, ``langchain-ollama``, ...).
"""

from __future__ import annotations

import logging
from typing import Any

from langchain.chat_models import init_chat_model
from langchain.embeddings import init_embeddings
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import Settings

logger = logging.getLogger(__name__)

BEDROCK_CHAT_PROVIDERS = frozenset({"bedrock_converse", "bedrock"})
BEDROCK_EMBEDDING_PROVIDER = "bedrock"
# Providers whose chat classes accept ``timeout`` and ``max_retries``.
_RETRYING_PROVIDERS = frozenset({"openai", "azure_openai", "anthropic", "groq", "mistralai"})


def aws_client_kwargs(settings: Settings) -> dict[str, Any]:
    """Region, optional explicit credentials and retry/timeout config for boto3.

    When ``AWS_ACCESS_KEY_ID`` / ``AWS_SECRET_ACCESS_KEY`` are unset, boto3's
    default chain (env vars, ``~/.aws`` profiles, instance roles) is used.
    """
    from botocore.config import Config

    kwargs: dict[str, Any] = {
        "region_name": settings.aws_region,
        "config": Config(
            connect_timeout=10,
            read_timeout=settings.llm_timeout_seconds,
            # Adaptive mode backs off on Bedrock throttling (common when
            # embedding a large document chunk by chunk).
            retries={"max_attempts": settings.llm_max_retries + 1, "mode": "adaptive"},
        ),
    }
    if settings.aws_access_key_id and settings.aws_secret_access_key:
        kwargs["aws_access_key_id"] = settings.aws_access_key_id
        kwargs["aws_secret_access_key"] = settings.aws_secret_access_key
    return kwargs


def chat_model_kwargs(settings: Settings) -> dict[str, Any]:
    """Provider-specific constructor arguments for the chat model."""
    provider = settings.llm_provider
    kwargs: dict[str, Any] = {}
    # Current Claude models reject temperature/top_p, so only send it if set.
    if settings.llm_temperature is not None:
        kwargs["temperature"] = settings.llm_temperature

    if provider in BEDROCK_CHAT_PROVIDERS:
        kwargs |= aws_client_kwargs(settings)
        kwargs["max_tokens"] = settings.llm_max_tokens
        if settings.llm_effort and provider == "bedrock_converse":
            kwargs["additional_model_request_fields"] = {
                "output_config": {"effort": settings.llm_effort}
            }
    elif provider in _RETRYING_PROVIDERS:
        kwargs["timeout"] = settings.llm_timeout_seconds
        kwargs["max_retries"] = settings.llm_max_retries
        if provider == "anthropic":
            kwargs["max_tokens"] = settings.llm_max_tokens
    return kwargs


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate the chat model named in the settings."""
    logger.info(
        "Chat model: %s / %s (effort=%s)",
        settings.llm_provider,
        settings.llm_model,
        settings.llm_effort or "default",
    )
    return init_chat_model(
        settings.llm_model,
        model_provider=settings.llm_provider,
        **chat_model_kwargs(settings),
    )


def build_embeddings(settings: Settings) -> Embeddings:
    """Instantiate the embedding model named in the settings."""
    logger.info("Embeddings: %s / %s", settings.embedding_provider, settings.embedding_model)
    kwargs: dict[str, Any] = {}
    if settings.embedding_provider == BEDROCK_EMBEDDING_PROVIDER:
        kwargs = aws_client_kwargs(settings)
    return init_embeddings(settings.embedding_model, provider=settings.embedding_provider, **kwargs)
