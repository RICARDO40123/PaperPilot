"""LangGraph agentic RAG orchestration."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from models.rag import AgenticAskResponse, AskRequest, RetrievalHit
from services import index_store
from services.agents.context import AgentContext
from services.agents.nodes import (
    generate_answer_node,
    grade_documents_node,
    guardrail_node,
    retrieve_node,
    rewrite_query_node,
)
from services.agents.state import AgentState
from services.rag_config import load_rag_config
from services.rag_pipeline import PaperNotIndexedError, _hits_to_sources, normalize_search_mode

_log = logging.getLogger("paperpilot.agentic_rag")


def _require_indexed(paper_id: str) -> None:
    status = index_store.get_status(paper_id)
    if not status.get("indexed"):
        raise PaperNotIndexedError(
            f"论文 {paper_id} 尚未建立 RAG 索引，请先完成上传与索引。"
        )


def _route_after_guardrail(state: AgentState) -> Literal["retrieve", "end"]:
    if state.get("in_scope"):
        return "retrieve"
    return "end"


def _route_after_grade(state: AgentState, config: RunnableConfig | None = None) -> Literal["generate", "rewrite"]:
    cfg = config or {}
    ctx = cfg.get("configurable", {}).get("agent_context")  # type: ignore[union-attr]
    max_attempts = ctx.max_retrieval_attempts if ctx else 2
    if state.get("documents_relevant"):
        return "generate"
    attempts = int(state.get("retrieval_attempts") or 0)
    if attempts >= max_attempts:
        return "generate"
    return "rewrite"


@lru_cache(maxsize=1)
def _build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("generate_answer", generate_answer_node)

    graph.add_edge(START, "guardrail")
    graph.add_conditional_edges(
        "guardrail",
        _route_after_guardrail,
        {"retrieve": "retrieve", "end": END},
    )
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        _route_after_grade,
        {"generate": "generate_answer", "rewrite": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate_answer", END)
    return graph.compile()


def _initial_state(req: AskRequest) -> AgentState:
    return AgentState(
        paper_id=req.paper_id,
        query=req.query.strip(),
        rewritten_query=None,
        top_k=req.top_k,
        use_hybrid=req.use_hybrid,
        hits=[],
        search_mode="hybrid",
        retrieval_attempts=0,
        reasoning_steps=[],
        in_scope=True,
        documents_relevant=False,
        answer="",
    )


async def run_agentic_ask(req: AskRequest) -> AgenticAskResponse:
    """Run agentic RAG graph and return structured response."""
    _require_indexed(req.paper_id)
    cfg = load_rag_config()
    agent_ctx = AgentContext(
        max_retrieval_attempts=cfg.agentic_max_retrieval_attempts,
        guardrail_threshold=cfg.agentic_guardrail_threshold,
    )

    graph = _build_graph()
    final = await graph.ainvoke(
        _initial_state(req),
        config={"configurable": {"agent_context": agent_ctx}},
    )

    hits: list[RetrievalHit] = list(final.get("hits") or [])
    answer = str(final.get("answer") or "").strip()
    search_mode = normalize_search_mode(str(final.get("search_mode") or "hybrid"))
    steps = list(final.get("reasoning_steps") or [])
    attempts = int(final.get("retrieval_attempts") or 0)

    if not answer and hits:
        answer = "根据提供的论文片段，无法生成完整回答。"
    if not answer:
        from services.rag_prompts import NO_RETRIEVAL_ANSWER

        answer = NO_RETRIEVAL_ANSWER

    return AgenticAskResponse(
        query=req.query,
        answer=answer,
        sources=_hits_to_sources(hits),
        chunks_used=len(hits),
        search_mode=search_mode,  # type: ignore[arg-type]
        reasoning_steps=steps,
        retrieval_attempts=attempts,
    )
