"""Tests for provider wiring (no network: clients are only constructed)."""

from __future__ import annotations

from pathlib import Path

from langchain_aws import BedrockEmbeddings, ChatBedrockConverse

from app.config import Settings
from app.providers import build_chat_model, build_embeddings, chat_model_kwargs


def bedrock_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "data_dir": tmp_path,
        "aws_region": "us-east-1",
        "aws_access_key_id": "AKIATESTTESTTESTTEST",
        "aws_secret_access_key": "test-secret",
    } | overrides
    return Settings(**values)


def test_defaults_are_claude_sonnet_on_bedrock_with_titan(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path)
    assert settings.llm_provider == "bedrock_converse"
    assert settings.llm_model == "us.anthropic.claude-sonnet-5"
    assert settings.embedding_provider == "bedrock"
    assert settings.embedding_model == "amazon.titan-embed-text-v2:0"
    assert settings.llm_temperature is None


def test_bedrock_kwargs_omit_temperature_and_pass_credentials(tmp_path: Path) -> None:
    kwargs = chat_model_kwargs(bedrock_settings(tmp_path))
    assert "temperature" not in kwargs, "Claude rejects sampling parameters"
    assert "additional_model_request_fields" not in kwargs
    assert kwargs["region_name"] == "us-east-1"
    assert kwargs["max_tokens"] == 16000
    assert kwargs["aws_access_key_id"].get_secret_value() == "AKIATESTTESTTESTTEST"


def test_effort_goes_into_output_config(tmp_path: Path) -> None:
    kwargs = chat_model_kwargs(bedrock_settings(tmp_path, llm_effort="low"))
    assert kwargs["additional_model_request_fields"] == {"output_config": {"effort": "low"}}


def test_without_explicit_keys_uses_default_chain(tmp_path: Path) -> None:
    settings = bedrock_settings(tmp_path, aws_access_key_id=None, aws_secret_access_key=None)
    kwargs = chat_model_kwargs(settings)
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs


def test_build_chat_model_and_embeddings(tmp_path: Path) -> None:
    settings = bedrock_settings(tmp_path, llm_effort="medium")
    llm = build_chat_model(settings)
    assert isinstance(llm, ChatBedrockConverse)
    assert llm.model_id == "us.anthropic.claude-sonnet-5"
    assert llm.region_name == "us-east-1"
    assert llm.temperature is None

    embeddings = build_embeddings(settings)
    assert isinstance(embeddings, BedrockEmbeddings)
    assert embeddings.model_id == "amazon.titan-embed-text-v2:0"
