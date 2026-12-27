"""Tests for agentic RAG graph (mocked LLM + retrieval)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from models.rag import AskRequest, RetrievalHit
from services.agents.agentic_rag import _build_graph, run_agentic_ask
from services.agents.context import AgentContext
from services.agents.prompts import OUT_OF_SCOPE_ANSWER
from services.agents.state import AgentState


def _hit(chunk_id: str, text: str, section: str = "方法") -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        chunk_text=text,
        section_title=section,
        score=1.0,
        search_mode="bm25",
        paper_id="paper-a",
    )


@pytest.fixture
def rag_index_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    index_dir = tmp_path / "rag_index"
    bm25_dir = index_dir / "bm25"
    bm25_dir.mkdir(parents=True)
    paper_id = "paper-a"
    chunks = [
        {
            "chunk_id": "c1",
            "chunk_text": "本文提出 Transformer 架构用于序列建模。",
            "section_title": "摘要",
        }
    ]
    (bm25_dir / f"{paper_id}.json").write_text(
        json.dumps({"paper_id": paper_id, "chunks": chunks}, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setenv("RAG_INDEX_DIR", str(index_dir))
    return index_dir


@pytest.fixture(autouse=True)
def _clear_graph_cache():
    _build_graph.cache_clear()
    yield
    _build_graph.cache_clear()


def test_guardrail_rejects_out_of_scope(rag_index_dir: Path):
    state = AgentState(
        paper_id="paper-a",
        query="今天北京天气怎么样？",
        top_k=3,
        use_hybrid=False,
        retrieval_attempts=0,
        reasoning_steps=[],
    )
    ctx = AgentContext(max_retrieval_attempts=2, guardrail_threshold=60)

    with patch(
        "services.agents.nodes.guardrail.llm.chat_json",
        return_value={"in_scope": False, "score": 10, "reason": "与论文无关"},
    ):
        graph = _build_graph()
        final = graph.invoke(
            state,
            config={"configurable": {"agent_context": ctx}},
        )

    assert final.get("in_scope") is False
    assert final.get("answer") == OUT_OF_SCOPE_ANSWER
    assert not final.get("hits")
    assert any("与论文无关" in s for s in final.get("reasoning_steps", []))


def test_agentic_happy_path_with_rewrite(rag_index_dir: Path):
    indexed = {"indexed": True, "chunk_count": 1}

    retrieval_calls: list[str] = []

    async def fake_search(paper_id, query, top_k, *, use_hybrid=True):
        retrieval_calls.append(query)
        if len(retrieval_calls) == 1:
            return [], "bm25"
        return [_hit("c1", "本文提出 Transformer 架构用于序列建模。")], "bm25"

    llm_responses = [
        {"in_scope": True, "score": 90, "reason": "论文相关问题"},
        {"relevant": False, "reason": "首次未命中"},
        {"rewritten_query": "Transformer 架构 序列建模"},
        {"relevant": True, "reason": "命中方法章节"},
    ]
    llm_idx = {"i": 0}

    def fake_chat_json(system, user):
        i = llm_idx["i"]
        llm_idx["i"] += 1
        return llm_responses[i]

    with (
        patch("services.agents.agentic_rag.index_store.get_status", return_value=indexed),
        patch(
            "services.agents.nodes.retrieve.retrieve_chunks",
            new=AsyncMock(side_effect=fake_search),
        ),
        patch("services.agents.nodes.guardrail.llm.chat_json", side_effect=fake_chat_json),
        patch("services.agents.nodes.grade.llm.chat_json", side_effect=fake_chat_json),
        patch("services.agents.nodes.rewrite.llm.chat_json", side_effect=fake_chat_json),
        patch(
            "services.agents.nodes.generate.llm.chat_text",
            return_value="本文提出了 Transformer 架构。",
        ),
    ):
        req = AskRequest(
            paper_id="paper-a",
            query="那篇文章的核心模型是啥？",
            top_k=3,
            use_hybrid=False,
        )
        resp = asyncio.run(run_agentic_ask(req))

    assert len(retrieval_calls) == 2
    assert resp.retrieval_attempts == 2
    assert resp.chunks_used == 1
    assert "Transformer" in resp.answer
    assert len(resp.reasoning_steps) >= 3
    assert resp.sources


def test_agentic_not_indexed_raises(rag_index_dir: Path):
    with patch(
        "services.agents.agentic_rag.index_store.get_status",
        return_value={"indexed": False, "chunk_count": 0},
    ):
        req = AskRequest(paper_id="paper-a", query="贡献是什么？")
        with pytest.raises(Exception) as exc:
            asyncio.run(run_agentic_ask(req))
        assert "尚未建立 RAG 索引" in str(exc.value)
