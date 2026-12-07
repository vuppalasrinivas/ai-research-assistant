"""Typed state shared by every node of the research agent graph."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

QueryType = Literal["retrieval", "summary", "chat"]


class RetrievedChunk(TypedDict):
    """A retrieved chunk, stored as plain data so checkpoints stay serialisable."""

    content: str
    source: str
    page: int | None
    score: float


class SourceRef(TypedDict):
    """A citation returned to the client."""

    source: str
    page: int | None
    snippet: str


class AgentState(TypedDict, total=False):
    """State flowing through the graph.

    ``messages`` is the only field that accumulates across turns (via the
    ``add_messages`` reducer and the checkpointer), which is what gives each
    ``session_id`` its conversation memory. Every other field is reset by the
    caller at the start of each turn (see :func:`app.graph.workflow.initial_state`).
    """

    messages: Annotated[list[AnyMessage], add_messages]
    question: str
    standalone_question: str
    query_type: QueryType
    has_index: bool
    target_source: str | None
    search_query: str
    documents: list[RetrievedChunk]
    retries: int
    answer: str
    sources: list[SourceRef]
