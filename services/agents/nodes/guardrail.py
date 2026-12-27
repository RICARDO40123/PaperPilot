"""Guardrail node: reject out-of-scope questions."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from services import llm
from services.agents.prompts import (
    OUT_OF_SCOPE_ANSWER,
    SYSTEM_GUARDRAIL,
    guardrail_user_message,
)
from services.agents.state import AgentState


def guardrail_node(state: AgentState, config: RunnableConfig | None = None) -> dict[str, Any]:
    cfg = config or {}
    ctx = cfg.get("configurable", {}).get("agent_context")  # type: ignore[union-attr]
    threshold = ctx.guardrail_threshold if ctx else 60
    query = (state.get("query") or "").strip()
    steps: list[str] = [f"范围判断：该问题是否与论文相关 —「{query[:80]}」"]

    try:
        result = llm.chat_json(SYSTEM_GUARDRAIL, guardrail_user_message(query))
        score = int(result.get("score", 0))
        in_scope = bool(result.get("in_scope", False))
        reason = str(result.get("reason", "") or "").strip()
        if score < threshold:
            in_scope = False
        steps.append(
            f"判断结果：{'与论文相关' if in_scope else '与论文无关'}"
            + (f"（{reason}）" if reason else "")
        )
    except Exception as exc:  # noqa: BLE001
        steps.append(f"范围判断失败，默认继续作答：{exc}")
        in_scope = True

    update: dict[str, Any] = {
        "in_scope": in_scope,
        "reasoning_steps": steps,
    }
    if not in_scope:
        update["answer"] = OUT_OF_SCOPE_ANSWER
        update["hits"] = []
        update["search_mode"] = "hybrid"
    return update
