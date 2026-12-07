"""Shared fixtures: an offline scripted chat model, fake embeddings and app clients."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun, CallbackManagerForLLMRun
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import ConfigDict, Field

from app.config import Settings
from app.main import create_app
from app.vectorstore import VectorStoreManager

DEFAULT_ANSWER = "The sky is blue because of Rayleigh scattering [physics.txt]."


def stage_of(messages: list[BaseMessage]) -> str:
    """Identify which node issued an LLM call from its system prompt."""
    system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
    assert isinstance(system, str)
    if "query classifier" in system:
        return "classify"
    if "standalone question" in system:
        return "condense"
    if "relevance grader" in system:
        return "grade"
    if "improve search queries" in system:
        return "rewrite"
    if "summary" in system:
        return "summary"
    if "context passages" in system:
        return "rag"
    return "chat"


Reply = str | Callable[[list[BaseMessage]], str]


class ScriptedChatModel(BaseChatModel):
    """Deterministic chat model that answers according to the calling node.

    ``replies`` maps a stage name (see :func:`stage_of`) to a fixed string or a
    callable; ``failing`` lists stages that raise, to exercise error paths.
    Every call is recorded in ``calls`` as ``(stage, messages)``.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    replies: dict[str, Any] = Field(default_factory=dict)
    failing: set[str] = Field(default_factory=set)
    calls: list[tuple[str, list[BaseMessage]]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def stages(self) -> list[str]:
        """Stages called so far, in order."""
        return [stage for stage, _ in self.calls]

    def _reply(self, messages: list[BaseMessage]) -> str:
        stage = stage_of(messages)
        self.calls.append((stage, messages))
        if stage in self.failing:
            raise RuntimeError(f"simulated {stage} failure")
        defaults: dict[str, Reply] = {
            "classify": "retrieval",
            "condense": lambda msgs: str(msgs[-1].content),
            "grade": "yes",
            "rewrite": "alternative search query",
            "summary": "Summary: the documents cover colour physics [physics.txt].",
            "rag": DEFAULT_ANSWER,
            "chat": "Hello! Ask me about your documents.",
        }
        reply = self.replies.get(stage, defaults[stage])
        return reply(messages) if callable(reply) else reply

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self._reply(messages)))])

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        text = self._reply(messages)
        for index, word in enumerate(text.split(" ")):
            token = word if index == 0 else f" {word}"
            yield ChatGenerationChunk(message=AIMessageChunk(content=token))


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of text per page."""
    objects: list[str] = []
    page_ids = [3 + 2 * i for i in range(len(pages))]
    font_id = 3 + 2 * len(pages)
    objects.append("<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    for text in pages:
        page_id = 3 + len(objects) - 2
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {page_id + 1} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse a Server-Sent Events body into ``(event, data)`` pairs."""
    events = []
    for frame in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in frame.splitlines() if ": " in line)
        events.append((fields["event"], json.loads(fields["data"])))
    return events


# ---------------------------------------------------------------------- fixtures
@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="fake",
        llm_model="scripted",
        embedding_provider="fake",
        embedding_model="deterministic",
        retrieval_k=3,
        summary_k=6,
        max_query_rewrites=2,
        max_upload_mb=1,
    )


@pytest.fixture
def fake_llm() -> ScriptedChatModel:
    return ScriptedChatModel()


@pytest.fixture
def embeddings() -> DeterministicFakeEmbedding:
    return DeterministicFakeEmbedding(size=32)


@pytest.fixture
def client(
    settings: Settings, fake_llm: ScriptedChatModel, embeddings: DeterministicFakeEmbedding
) -> Iterator[TestClient]:
    app = create_app(settings, llm=fake_llm, embeddings=embeddings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
async def store(settings: Settings, embeddings: DeterministicFakeEmbedding) -> VectorStoreManager:
    """A vector store pre-loaded with two small documents."""
    manager = VectorStoreManager(embeddings, settings.index_dir)
    await manager.add_document(
        "physics.txt",
        [
            Document(
                "The sky is blue due to Rayleigh scattering.",
                metadata={"source": "physics.txt", "page": None},
            ),
            Document(
                "Sunsets are red because light travels further.",
                metadata={"source": "physics.txt", "page": None},
            ),
        ],
    )
    await manager.add_document(
        "history.pdf",
        [
            Document(
                "The printing press was invented around 1440.",
                metadata={"source": "history.pdf", "page": 1},
            ),
            Document(
                "Gutenberg printed the first Bible.", metadata={"source": "history.pdf", "page": 2}
            ),
        ],
    )
    return manager
