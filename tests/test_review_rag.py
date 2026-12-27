"""Tests for cross-paper review RAG context building."""

from __future__ import annotations

from unittest.mock import patch

from models.rag import RetrievalHit
from services.analyze_pipeline import build_review_user_message


def _hit(paper_id: str, text: str) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=f"{paper_id}_0",
        chunk_text=text,
        section_title="Experiments",
        score=1.0,
        search_mode="hybrid",
        paper_id=paper_id,
    )


def test_review_without_rag_papernote_only():
    msg, meta = build_review_user_message(
        ["note A", "note B"],
        use_rag=False,
    )
    assert "note A" in msg
    assert "原文检索片段" not in msg
    assert meta["context_mode"] == "papernote"
    assert meta["chunks_used"] == 0


def test_review_with_rag_injects_per_paper_blocks():
    hits = [
        _hit("p1", "FLARE22 dataset evaluation"),
        _hit("p2", "hip ultrasound benchmark"),
    ]
    with patch(
        "services.retrieval.search_multi_sync",
        return_value=hits,
    ):
        msg, meta = build_review_user_message(
            ["note A", "note B"],
            paper_ids=["p1", "p2"],
            paper_titles=["Paper One", "Paper Two"],
            use_rag=True,
            rag_query="dataset experiments",
        )
    assert "原文检索片段" in msg
    assert "FLARE22" in msg
    assert "Paper One 原文片段" in msg
    assert meta["context_mode"] == "papernote_and_rag"
    assert meta["chunks_used"] == 2
    assert meta["rag_query"] == "dataset experiments"
