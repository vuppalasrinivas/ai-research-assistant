"""Graph wiring plus a small service facade used by the API layer.

Flow::

    START -> classify_query -(chat / empty index)----------------------> generate -> END
                            \\-(retrieval / summary)-> retrieve
    retrieve -(summary)----------------------------------------------> generate
             \\-(retrieval)-> grade_documents -(relevant chunks)-------> generate
                                             \\-(none, retries left)-> rewrite_query -> retrieve
                                             \\-(none, no retries)---> generate (fallback)
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import partial
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.config import Settings
from app.graph.nodes import (
    AgentNodes,
    message_text,
    route_after_classify,
    route_after_grading,
    route_after_retrieve,
)
from app.graph.state import AgentState, QueryType, SourceRef
from app.vectorstore import VectorStoreManager

logger = logging.getLogger(__name__)

# Plenty for classify + 3 x (retrieve, grade) + 2 x rewrite + generate.
RECURSION_LIMIT = 25


def build_graph(
    llm: BaseChatModel,
    store: VectorStoreManager,
    settings: Settings,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Wire the agent graph and compile it with a checkpointer for memory."""
    nodes = AgentNodes(llm, store, settings)
    graph = StateGraph(AgentState)

    graph.add_node("classify_query", nodes.classify_query)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade_documents", nodes.grade_documents)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("generate", nodes.generate)

    graph.add_edge(START, "classify_query")
    graph.add_conditional_edges(
        "classify_query",
        route_after_classify,
        {"retrieve": "retrieve", "generate": "generate"},
    )
    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {"grade_documents": "grade_documents", "generate": "generate"},
    )
    graph.add_conditional_edges(
        "grade_documents",
        partial(route_after_grading, max_rewrites=settings.max_query_rewrites),
        {"generate": "generate", "rewrite_query": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate", END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def initial_state(question: str) -> AgentState:
    """Per-turn input: appends the question and resets all per-turn fields."""
    return AgentState(
        messages=[HumanMessage(question)],
        question=question,
        standalone_question=question,
        search_query=question,
        target_source=None,
        documents=[],
        retries=0,
        answer="",
        sources=[],
    )


def thread_config(session_id: str) -> RunnableConfig:
    """Run config that scopes checkpointed memory to one session."""
    return {"configurable": {"thread_id": session_id}, "recursion_limit": RECURSION_LIMIT}


@dataclass(frozen=True)
class AgentResult:
    """Final outcome of one agent turn."""

    answer: str
    sources: list[SourceRef]
    query_type: QueryType


class ResearchAgent:
    """Facade over the compiled graph for blocking and streaming queries."""

    def __init__(self, graph: CompiledStateGraph) -> None:
        self.graph = graph

    async def ask(self, question: str, session_id: str) -> AgentResult:
        """Run one turn and return the final answer with sources."""
        state = await self.graph.ainvoke(initial_state(question), thread_config(session_id))
        return AgentResult(
            answer=state.get("answer", ""),
            sources=state.get("sources", []),
            query_type=state.get("query_type", "retrieval"),
        )

    async def astream(self, question: str, session_id: str) -> AsyncIterator[dict[str, Any]]:
        """Run one turn, yielding ``token`` events then a final ``result`` event.

        Only tokens produced inside the ``generate`` node are forwarded; the
        auxiliary LLM calls (classification, grading, rewriting) stay internal.
        When ``generate`` returns a canned answer without calling the LLM, the
        whole answer is emitted as a single token.
        """
        streamed_any = False
        final: dict[str, Any] = {}
        query_type: QueryType = "retrieval"

        async for mode, payload in self.graph.astream(
            initial_state(question),
            thread_config(session_id),
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                chunk, metadata = payload
                if metadata.get("langgraph_node") != "generate":
                    continue
                if not isinstance(chunk, AIMessageChunk):
                    continue  # full messages written to state, not live tokens
                text = message_text(chunk)
                if text:
                    streamed_any = True
                    yield {"event": "token", "data": {"content": text}}
            elif mode == "updates":
                for node, update in payload.items():
                    if not isinstance(update, dict):
                        continue
                    if node == "classify_query":
                        query_type = update.get("query_type", query_type)
                    elif node == "generate":
                        final = update

        if not streamed_any and final.get("answer"):
            yield {"event": "token", "data": {"content": final["answer"]}}

        yield {
            "event": "result",
            "data": {
                "answer": final.get("answer", ""),
                "sources": final.get("sources", []),
                "query_type": query_type,
            },
        }

    async def reset_session(self, session_id: str) -> None:
        """Forget a session's conversation history."""
        checkpointer = self.graph.checkpointer
        if isinstance(checkpointer, BaseCheckpointSaver):
            await checkpointer.adelete_thread(session_id)
            logger.info("Cleared memory for session %s", session_id)
