"""Retrieve node: hybrid/BM25 search for current query."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from models.rag import RetrievalHit
from services.agents.state import AgentState
from services.agents.tools import retrieve_chunks
from services.retrieval import rerank_hits_for_query


def _merge_hits(
    existing: list[RetrievalHit],
    new_hits: list[RetrievalHit],
    *,
    top_k: int,
    query: str,
) -> list[RetrievalHit]:
    by_id: dict[str, RetrievalHit] = {h.chunk_id: h for h in existing}
    for hit in new_hits:
        prev = by_id.get(hit.chunk_id)
        if prev is None or hit.score > prev.score:
            by_id[hit.chunk_id] = hit
    merged = sorted(by_id.values(), key=lambda h: h.score, reverse=True)[:top_k]
    return rerank_hits_for_query(merged, query)


async def retrieve_node(state: AgentState, config: RunnableConfig | None = None) -> dict[str, Any]:
    paper_id = state["paper_id"]
    query = (state.get("rewritten_query") or state.get("query") or "").strip()
    original_query = (state.get("query") or "").strip()
    top_k = int(state.get("top_k") or 5)
    use_hybrid = bool(state.get("use_hybrid", True))
    attempts = int(state.get("retrieval_attempts") or 0) + 1

    new_hits, search_mode = await retrieve_chunks(
        paper_id,
        query,
        top_k=top_k,
        use_hybrid=use_hybrid,
    )
    hits = _merge_hits(
        list(state.get("hits") or []),
        new_hits,
        top_k=top_k,
        query=original_query or query,
    )

    label = "改写后查询" if state.get("rewritten_query") else "原始查询"
    steps = [
        f"检索（第 {attempts} 次，{label}）：命中 {len(hits)} 条，模式 {search_mode}"
    ]
    if query:
        steps.append(f"检索查询：{query[:120]}")

    return {
        "hits": hits,
        "search_mode": search_mode,
        "retrieval_attempts": attempts,
        "reasoning_steps": steps,
    }
