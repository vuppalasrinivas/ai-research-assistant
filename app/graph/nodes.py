"""Node and routing functions for the research agent graph.

Nodes are methods on :class:`AgentNodes` so the LLM, vector store and settings
are injected (and easily faked in tests). Routing functions are pure functions
of the state, which keeps the graph's control flow trivially unit-testable.

Failure policy: auxiliary LLM calls (classify, condense, grade, rewrite) degrade
gracefully and log a warning, because the agent can still produce a useful
answer without them. A failure in ``generate`` or in retrieval raises
:class:`~app.exceptions.LLMError`, which the API turns into a 502.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from app.config import Settings
from app.exceptions import LLMError
from app.graph import prompts
from app.graph.state import AgentState, QueryType, RetrievedChunk, SourceRef
from app.vectorstore import VectorStoreManager

logger = logging.getLogger(__name__)

_QUERY_TYPES: tuple[QueryType, ...] = ("summary", "chat", "retrieval")
_SNIPPET_CHARS = 240
_GRADE_CONCURRENCY = 4


# --------------------------------------------------------------------- helpers
def message_text(message: BaseMessage) -> str:
    """Return the plain text of a message whose content may be str or blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def parse_query_type(text: str) -> QueryType:
    """Map a free-form classifier reply onto a query type (default: retrieval)."""
    cleaned = text.strip().lower().strip("\"'`.* ")
    for label in _QUERY_TYPES:
        if cleaned.startswith(label):
            return label
    for label in _QUERY_TYPES:
        if re.search(rf"\b{label}\b", cleaned):
            return label
    return "retrieval"


def is_relevant(grade: str) -> bool:
    """Interpret a grader reply; anything starting with 'yes' counts as relevant."""
    return grade.strip().lower().strip("\"'`.* ").startswith("yes")


def citation_label(source: str, page: int | None) -> str:
    """Format a citation label such as ``[report.pdf, p. 3]``."""
    return f"[{source}, p. {page}]" if page is not None else f"[{source}]"


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as labelled context passages for the LLM."""
    return "\n\n---\n\n".join(
        f"{citation_label(c['source'], c['page'])}\n{c['content'].strip()}" for c in chunks
    )


def build_sources(chunks: list[RetrievedChunk]) -> list[SourceRef]:
    """Deduplicate chunks into citations, preserving retrieval order."""
    seen: set[tuple[str, int | None]] = set()
    sources: list[SourceRef] = []
    for chunk in chunks:
        key = (chunk["source"], chunk["page"])
        if key in seen:
            continue
        seen.add(key)
        snippet = " ".join(chunk["content"].split())
        if len(snippet) > _SNIPPET_CHARS:
            snippet = snippet[:_SNIPPET_CHARS].rstrip() + "…"
        sources.append(SourceRef(source=chunk["source"], page=chunk["page"], snippet=snippet))
    return sources


def match_source(question: str, document_names: list[str]) -> str | None:
    """Return the ingested document the question names explicitly, if any.

    Matches the full file name or its stem as a whole word, case-insensitively,
    preferring the longest match (so ``report-2024.pdf`` beats ``report.pdf``).
    """
    lowered = question.lower()
    best: str | None = None
    for name in document_names:
        stem = Path(name).stem.lower()
        candidates = [name.lower()] + ([stem] if len(stem) >= 3 else [])
        mentioned = any(re.search(rf"(?<!\w){re.escape(c)}(?!\w)", lowered) for c in candidates)
        if mentioned and (best is None or len(name) > len(best)):
            best = name
    return best


# ----------------------------------------------------------------------- nodes
class AgentNodes:
    """The graph's node implementations, bound to their dependencies."""

    def __init__(self, llm: BaseChatModel, store: VectorStoreManager, settings: Settings) -> None:
        self._llm = llm
        self._store = store
        self._settings = settings

    def _history(self, state: AgentState) -> list[AnyMessage]:
        """Prior conversation turns (excluding the current question), trimmed."""
        limit = self._settings.history_messages
        previous = state.get("messages", [])[:-1]
        return previous[-limit:] if limit else []

    async def classify_query(self, state: AgentState) -> dict[str, Any]:
        """Decide whether the question needs retrieval, a summary, or plain chat.

        Also resolves follow-up questions into a standalone question (using the
        conversation history) and detects a document named in the question.
        """
        question = state["question"]
        names = self._store.document_names()
        history = self._history(state)

        query_type: QueryType = "retrieval"
        try:
            system = prompts.CLASSIFY_SYSTEM.format(documents=", ".join(names[:50]) or "none")
            reply = await self._llm.ainvoke(
                [SystemMessage(system), *history, HumanMessage(question)]
            )
            query_type = parse_query_type(message_text(reply))
        except Exception as exc:  # degrade: assume the safest path
            logger.warning("classify_query failed (%s); defaulting to retrieval", exc)

        standalone = question
        if history and query_type != "chat":
            try:
                reply = await self._llm.ainvoke(
                    [SystemMessage(prompts.CONDENSE_SYSTEM), *history, HumanMessage(question)]
                )
                standalone = message_text(reply).strip() or question
            except Exception as exc:
                logger.warning("Condensing follow-up failed (%s); using raw question", exc)

        target = match_source(standalone, names) if query_type != "chat" else None
        logger.info(
            "Classified %r as %s (standalone=%r, target=%s, docs=%d)",
            question,
            query_type,
            standalone,
            target,
            len(names),
        )
        return {
            "query_type": query_type,
            "has_index": not self._store.is_empty,
            "target_source": target,
            "standalone_question": standalone,
            "search_query": standalone,
        }

    async def retrieve(self, state: AgentState) -> dict[str, Any]:
        """Fetch the top-k chunks for the current search query from FAISS."""
        is_summary = state.get("query_type") == "summary"
        k = self._settings.summary_k if is_summary else self._settings.retrieval_k
        query = state["search_query"]
        results = await self._store.search(query, k=k, source=state.get("target_source"))
        documents = [
            RetrievedChunk(
                content=doc.page_content,
                source=str(doc.metadata.get("source", "unknown")),
                page=doc.metadata.get("page"),
                score=score,
            )
            for doc, score in results
        ]
        logger.info("Retrieved %d chunk(s) for %r (k=%d)", len(documents), query, k)
        return {"documents": documents}

    async def grade_documents(self, state: AgentState) -> dict[str, Any]:
        """Drop retrieved chunks the LLM judges irrelevant to the question.

        Grading runs concurrently. If grading a chunk fails, the chunk is kept:
        a false positive is cheaper than discarding the only good passage.
        """
        documents = state.get("documents", [])
        if not documents:
            return {"documents": []}
        question = state.get("standalone_question") or state["question"]
        batch = [
            [
                SystemMessage(prompts.GRADE_SYSTEM),
                HumanMessage(f"Question: {question}\n\nDocument excerpt:\n{doc['content']}"),
            ]
            for doc in documents
        ]
        replies = await self._llm.abatch(
            batch, config={"max_concurrency": _GRADE_CONCURRENCY}, return_exceptions=True
        )
        relevant: list[RetrievedChunk] = []
        for doc, reply in zip(documents, replies, strict=True):
            if isinstance(reply, Exception):
                logger.warning("Grading failed for %s (%s); keeping chunk", doc["source"], reply)
                relevant.append(doc)
            elif is_relevant(message_text(reply)):
                relevant.append(doc)
        logger.info("Graded chunks: %d/%d relevant", len(relevant), len(documents))
        return {"documents": relevant}

    async def rewrite_query(self, state: AgentState) -> dict[str, Any]:
        """Rephrase the search query after a retrieval that found nothing relevant."""
        retries = state.get("retries", 0) + 1
        previous = state["search_query"]
        question = state.get("standalone_question") or state["question"]
        new_query = previous
        try:
            reply = await self._llm.ainvoke(
                [
                    SystemMessage(prompts.REWRITE_SYSTEM),
                    HumanMessage(f"Original question: {question}\nPrevious query: {previous}"),
                ]
            )
            new_query = message_text(reply).strip().strip("\"'") or previous
        except Exception as exc:
            logger.warning("rewrite_query failed (%s); retrying with the same query", exc)
        logger.info("Rewrite %d: %r -> %r", retries, previous, new_query)
        return {"search_query": new_query, "retries": retries}

    async def generate(self, state: AgentState) -> dict[str, Any]:
        """Produce the final answer, grounded in the retrieved chunks when needed.

        Raises:
            LLMError: If the LLM call fails.
        """
        question = state["question"]
        query_type = state.get("query_type", "retrieval")
        documents = state.get("documents", [])
        history = self._history(state)

        if query_type == "chat":
            messages: list[BaseMessage] = [
                SystemMessage(prompts.CHAT_SYSTEM),
                *history,
                HumanMessage(question),
            ]
        elif not documents:
            answer = (
                prompts.NOT_FOUND_ANSWER if state.get("has_index") else prompts.NO_DOCUMENTS_ANSWER
            )
            logger.info("No context available; returning fallback answer")
            return {"answer": answer, "sources": [], "messages": [AIMessage(answer)]}
        else:
            system = prompts.SUMMARY_SYSTEM if query_type == "summary" else prompts.RAG_SYSTEM
            prompt = f"Context passages:\n\n{format_context(documents)}\n\nQuestion: {question}"
            messages = [SystemMessage(system), *history, HumanMessage(prompt)]

        try:
            reply = await self._llm.ainvoke(messages)
        except Exception as exc:
            logger.exception("LLM generation failed")
            raise LLMError(f"The language model failed to generate an answer: {exc}") from exc

        answer = message_text(reply).strip()
        if not answer:
            # e.g. a safety refusal (Bedrock: stopReason "refusal" / "content_filtered").
            metadata = reply.response_metadata or {}
            stop_reason = metadata.get("stopReason") or metadata.get("stop_reason")
            logger.warning("LLM returned no answer text (stop reason: %s)", stop_reason)
            answer = prompts.DECLINED_ANSWER
            return {"answer": answer, "sources": [], "messages": [AIMessage(answer)]}
        sources = build_sources(documents) if query_type != "chat" else []
        logger.info("Generated answer (%d chars, %d source(s))", len(answer), len(sources))
        # Store a plain AIMessage so the checkpoint keeps only the answer text.
        return {"answer": answer, "sources": sources, "messages": [AIMessage(answer)]}


# --------------------------------------------------------------------- routing
def route_after_classify(state: AgentState) -> Literal["retrieve", "generate"]:
    """Chat goes straight to generation; so does anything when the index is empty."""
    if state.get("query_type") == "chat" or not state.get("has_index"):
        return "generate"
    return "retrieve"


def route_after_retrieve(state: AgentState) -> Literal["grade_documents", "generate"]:
    """Summaries want broad coverage, so they skip per-chunk relevance grading."""
    return "generate" if state.get("query_type") == "summary" else "grade_documents"


def route_after_grading(
    state: AgentState, max_rewrites: int
) -> Literal["generate", "rewrite_query"]:
    """Generate if any chunk survived grading; otherwise rewrite until out of retries."""
    if state.get("documents"):
        return "generate"
    if state.get("retries", 0) < max_rewrites:
        return "rewrite_query"
    return "generate"
