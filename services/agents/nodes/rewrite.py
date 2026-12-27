"""Rewrite node: improve query for another retrieval pass."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig

from services import llm
from services.agents.prompts import SYSTEM_REWRITE, rewrite_user_message
from services.agents.state import AgentState


def rewrite_query_node(state: AgentState, config: RunnableConfig | None = None) -> dict[str, Any]:
    query = (state.get("query") or "").strip()
    attempt = int(state.get("retrieval_attempts") or 0)
    steps: list[str] = ["改写查询：准备二次检索"]

    try:
        result = llm.chat_json(
            SYSTEM_REWRITE,
            rewrite_user_message(query, attempt),
        )
        rewritten = str(result.get("rewritten_query") or "").strip() or query
        steps.append(f"改写结果：{rewritten[:120]}")
    except Exception as exc:  # noqa: BLE001
        rewritten = query
        steps.append(f"改写失败，沿用原查询：{exc}")

    return {"rewritten_query": rewritten, "reasoning_steps": steps}
