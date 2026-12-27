"""Grade node: decide if retrieved chunks are relevant."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from services import llm
from services.agents.prompts import SYSTEM_GRADE, grade_user_message
from services.agents.state import AgentState
from services.retrieval import hits_likely_relevant


def grade_documents_node(state: AgentState, config: RunnableConfig | None = None) -> dict[str, Any]:
    original_query = (state.get("query") or "").strip()
    query = (state.get("rewritten_query") or original_query).strip()
    hits = state.get("hits") or []
    steps: list[str] = []

    if not hits:
        steps.append("相关性评估：无检索结果，判定为不相关")
        return {"documents_relevant": False, "reasoning_steps": steps}

    lexical_ok = hits_likely_relevant(original_query, hits) or hits_likely_relevant(query, hits)

    try:
        result = llm.chat_json(SYSTEM_GRADE, grade_user_message(query, hits))
        llm_relevant = bool(result.get("relevant", False))
        reason = str(result.get("reason", "") or "").strip()
        relevant = llm_relevant or lexical_ok
        label = "相关" if relevant else "不相关"
        if relevant and not llm_relevant and lexical_ok:
            label = "相关（关键词命中）"
        steps.append(
            f"相关性评估：{label}"
            + (f"（{reason}）" if reason else "")
        )
    except Exception as exc:  # noqa: BLE001
        relevant = lexical_ok or True
        steps.append(
            f"相关性评估失败，{'关键词命中' if lexical_ok else '默认相关'}：{exc}"
        )

    return {"documents_relevant": relevant, "reasoning_steps": steps}
