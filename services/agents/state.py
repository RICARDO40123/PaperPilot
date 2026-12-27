"""LangGraph state for agentic RAG."""

from __future__ import annotations

from typing import Annotated, TypedDict

from models.rag import RetrievalHit


def _append_steps(existing: list[str], new: list[str]) -> list[str]:
    return existing + new


class AgentState(TypedDict, total=False):
    paper_id: str
    query: str
    rewritten_query: str | None
    top_k: int
    use_hybrid: bool
    hits: list[RetrievalHit]
    search_mode: str
    retrieval_attempts: int
    reasoning_steps: Annotated[list[str], _append_steps]
    in_scope: bool
    documents_relevant: bool
    answer: str
