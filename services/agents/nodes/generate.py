"""Generate node: grounded answer from retrieved chunks."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from services import llm
from services.agents.state import AgentState
from services.rag_prompts import NO_RETRIEVAL_ANSWER, SYSTEM_RAG, build_rag_user_message


def generate_answer_node(state: AgentState, config: RunnableConfig | None = None) -> dict[str, Any]:
    user_query = (state.get("query") or "").strip()
    query = (state.get("rewritten_query") or user_query).strip()
    hits = state.get("hits") or []
    steps = ["生成回答：基于检索片段调用 LLM"]

    if not hits:
        return {
            "answer": NO_RETRIEVAL_ANSWER,
            "reasoning_steps": steps + ["无可用片段，返回拒答模板"],
        }

    user_msg = build_rag_user_message(query, hits)
    answer = llm.chat_text(SYSTEM_RAG, user_msg)
    return {"answer": answer, "reasoning_steps": steps}
