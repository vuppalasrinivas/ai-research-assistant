"""Tests for the agent's routing functions, helpers and end-to-end graph paths."""

from __future__ import annotations

import itertools

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.config import Settings
from app.exceptions import LLMError
from app.graph import prompts
from app.graph.nodes import (
    build_sources,
    citation_label,
    is_relevant,
    match_source,
    parse_query_type,
    route_after_classify,
    route_after_grading,
    route_after_retrieve,
)
from app.graph.state import RetrievedChunk
from app.graph.workflow import build_graph, initial_state, thread_config
from app.vectorstore import VectorStoreManager
from tests.conftest import DEFAULT_ANSWER, ScriptedChatModel

CHUNK = RetrievedChunk(content="text", source="a.pdf", page=1, score=0.1)


# ----------------------------------------------------------------- routing
@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"query_type": "chat", "has_index": True}, "generate"),
        ({"query_type": "chat", "has_index": False}, "generate"),
        ({"query_type": "retrieval", "has_index": False}, "generate"),
        ({"query_type": "summary", "has_index": False}, "generate"),
        ({"query_type": "retrieval", "has_index": True}, "retrieve"),
        ({"query_type": "summary", "has_index": True}, "retrieve"),
    ],
)
def test_route_after_classify(state: dict, expected: str) -> None:
    assert route_after_classify(state) == expected


@pytest.mark.parametrize(
    ("query_type", "expected"),
    [("summary", "generate"), ("retrieval", "grade_documents")],
)
def test_route_after_retrieve(query_type: str, expected: str) -> None:
    assert route_after_retrieve({"query_type": query_type}) == expected


@pytest.mark.parametrize(
    ("documents", "retries", "expected"),
    [
        ([CHUNK], 0, "generate"),
        ([CHUNK], 2, "generate"),
        ([], 0, "rewrite_query"),
        ([], 1, "rewrite_query"),
        ([], 2, "generate"),
    ],
)
def test_route_after_grading(documents: list, retries: int, expected: str) -> None:
    state = {"documents": documents, "retries": retries}
    assert route_after_grading(state, max_rewrites=2) == expected


# ----------------------------------------------------------------- helpers
@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("retrieval", "retrieval"),
        ("Summary", "summary"),
        ("chat.", "chat"),
        ("**chat**", "chat"),
        ("The category is: summary", "summary"),
        ("no idea", "retrieval"),
        ("", "retrieval"),
    ],
)
def test_parse_query_type(reply: str, expected: str) -> None:
    assert parse_query_type(reply) == expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [("yes", True), ("Yes.", True), ("YES, it is", True), ("no", False), ("", False)],
)
def test_is_relevant(reply: str, expected: bool) -> None:
    assert is_relevant(reply) is expected


def test_match_source_prefers_longest_and_whole_words() -> None:
    names = ["report.pdf", "report-2024.pdf", "notes.md"]
    assert match_source("Summarize report-2024.pdf please", names) == "report-2024.pdf"
    assert match_source("what does the REPORT say?", names) == "report.pdf"
    assert match_source("any footnotes?", names) is None  # 'notes' inside a word
    assert match_source("general question", names) is None


def test_build_sources_dedupes_and_truncates() -> None:
    long = "word " * 200
    chunks = [
        RetrievedChunk(content=long, source="a.pdf", page=1, score=0.1),
        RetrievedChunk(content="dup", source="a.pdf", page=1, score=0.2),
        RetrievedChunk(content="other", source="b.md", page=None, score=0.3),
    ]
    sources = build_sources(chunks)
    assert [(s["source"], s["page"]) for s in sources] == [("a.pdf", 1), ("b.md", None)]
    assert sources[0]["snippet"].endswith("…")
    assert citation_label("a.pdf", 3) == "[a.pdf, p. 3]"
    assert citation_label("b.md", None) == "[b.md]"


# --------------------------------------------------------------- graph runs
async def run_graph(
    llm: ScriptedChatModel,
    store: VectorStoreManager,
    settings: Settings,
    question: str,
    session_id: str = "s1",
    graph=None,
) -> tuple[list[str], dict]:
    """Run one turn and return (visited node names, final state)."""
    graph = graph or build_graph(llm, store, settings)
    visited: list[str] = []
    async for update in graph.astream(
        initial_state(question), thread_config(session_id), stream_mode="updates"
    ):
        visited.extend(update.keys())
    state = await graph.aget_state(thread_config(session_id))
    return visited, state.values


async def test_retrieval_path_with_relevant_chunks(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    visited, state = await run_graph(fake_llm, store, settings, "Why is the sky blue?")

    assert visited == ["classify_query", "retrieve", "grade_documents", "generate"]
    assert state["answer"] == DEFAULT_ANSWER
    assert state["sources"], "sources should be cited"
    assert fake_llm.stages().count("grade") == settings.retrieval_k


async def test_chat_path_skips_retrieval(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    fake_llm.replies["classify"] = "chat"
    visited, state = await run_graph(fake_llm, store, settings, "hi there!")

    assert visited == ["classify_query", "generate"]
    assert state["sources"] == []
    assert fake_llm.stages() == ["classify", "chat"]


async def test_summary_path_skips_grading(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    fake_llm.replies["classify"] = "summary"
    visited, state = await run_graph(fake_llm, store, settings, "Summarize everything")

    assert visited == ["classify_query", "retrieve", "generate"]
    assert "grade" not in fake_llm.stages()
    assert state["answer"].startswith("Summary:")


async def test_summary_targets_named_document(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    fake_llm.replies["classify"] = "summary"
    _, state = await run_graph(fake_llm, store, settings, "Summarize history.pdf")

    assert state["target_source"] == "history.pdf"
    assert {s["source"] for s in state["sources"]} == {"history.pdf"}
    assert {s["page"] for s in state["sources"]} == {1, 2}


async def test_irrelevant_chunks_trigger_max_two_rewrites(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    fake_llm.replies["grade"] = "no"
    visited, state = await run_graph(fake_llm, store, settings, "What is the GDP of Mars?")

    assert visited == [
        "classify_query",
        "retrieve", "grade_documents", "rewrite_query",
        "retrieve", "grade_documents", "rewrite_query",
        "retrieve", "grade_documents",
        "generate",
    ]  # fmt: skip
    assert state["retries"] == 2
    assert state["answer"] == prompts.NOT_FOUND_ANSWER
    assert state["sources"] == []
    assert "rag" not in fake_llm.stages(), "no LLM answer without context"


async def test_rewrite_then_success(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    # First retrieval: everything irrelevant. After one rewrite: relevant.
    grades = itertools.chain(["no"] * settings.retrieval_k, itertools.repeat("yes"))
    fake_llm.replies["grade"] = lambda _msgs: next(grades)
    visited, state = await run_graph(fake_llm, store, settings, "colour of the sky?")

    assert visited.count("rewrite_query") == 1
    assert visited[-1] == "generate"
    assert state["search_query"] == "alternative search query"
    assert state["answer"] == DEFAULT_ANSWER


async def test_empty_index_short_circuits(
    fake_llm: ScriptedChatModel, settings: Settings, embeddings
) -> None:
    empty = VectorStoreManager(embeddings, settings.index_dir)
    visited, state = await run_graph(fake_llm, empty, settings, "What is in my files?")

    assert visited == ["classify_query", "generate"]
    assert state["answer"] == prompts.NO_DOCUMENTS_ANSWER


async def test_classifier_failure_defaults_to_retrieval(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    fake_llm.failing.add("classify")
    visited, state = await run_graph(fake_llm, store, settings, "Why is the sky blue?")

    assert state["query_type"] == "retrieval"
    assert "retrieve" in visited


async def test_grader_failure_keeps_chunks(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    fake_llm.failing.add("grade")
    visited, state = await run_graph(fake_llm, store, settings, "Why is the sky blue?")

    assert "rewrite_query" not in visited
    assert len(state["documents"]) == settings.retrieval_k


async def test_generate_failure_raises_llm_error(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    fake_llm.failing.add("rag")
    with pytest.raises(LLMError):
        await run_graph(fake_llm, store, settings, "Why is the sky blue?")


async def test_empty_llm_answer_returns_declined_message(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    fake_llm.replies["rag"] = ""  # e.g. a safety refusal with no text
    _, state = await run_graph(fake_llm, store, settings, "Why is the sky blue?")

    assert state["answer"] == prompts.DECLINED_ANSWER
    assert state["sources"] == []


async def test_conversation_memory_per_session(
    fake_llm: ScriptedChatModel, store: VectorStoreManager, settings: Settings
) -> None:
    graph = build_graph(fake_llm, store, settings, checkpointer=InMemorySaver())
    await run_graph(fake_llm, store, settings, "Why is the sky blue?", "alice", graph)
    fake_llm.calls.clear()
    _, state = await run_graph(fake_llm, store, settings, "And sunsets?", "alice", graph)

    # Two turns: human, ai, human, ai.
    assert [m.type for m in state["messages"]] == ["human", "ai", "human", "ai"]
    # Follow-up gets condensed, and generation sees the earlier turn.
    assert "condense" in fake_llm.stages()
    rag_messages = next(msgs for stage, msgs in fake_llm.calls if stage == "rag")
    assert any(m.content == "Why is the sky blue?" for m in rag_messages)

    # A different session starts with a clean history.
    fake_llm.calls.clear()
    _, other = await run_graph(fake_llm, store, settings, "Hello?", "bob", graph)
    assert len(other["messages"]) == 2
    assert "condense" not in fake_llm.stages()
