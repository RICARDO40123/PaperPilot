"""Tests for hybrid retrieval (RRF) and BM25 fallback."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from models.rag import RetrievalHit
from services import retrieval


def _write_bm25_corpus(index_dir: Path, paper_id: str, chunks: list[dict]) -> None:
    bm25_dir = index_dir / "bm25"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    payload = {"paper_id": paper_id, "chunks": chunks}
    (bm25_dir / f"{paper_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


@pytest.fixture
def rag_index_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    index_dir = tmp_path / "rag_index"
    index_dir.mkdir()
    monkeypatch.setenv("RAG_INDEX_DIR", str(index_dir))
    return index_dir


def test_rrf_merge_boosts_chunks_in_both_lists():
    scores = retrieval.rrf_merge(
        [["a", "b", "c"], ["b", "a", "d"]],
        k=60,
    )
    assert scores["b"] > scores["c"]
    assert scores["b"] > scores["d"]
    assert scores["a"] > scores["c"]


def test_bm25_term_query_returns_relevant_chunk(rag_index_dir: Path):
    paper_id = "paper-term"
    _write_bm25_corpus(
        rag_index_dir,
        paper_id,
        [
            {
                "chunk_id": f"{paper_id}_0",
                "chunk_text": "introduction background overview",
                "section_title": "Introduction",
            },
            {
                "chunk_id": f"{paper_id}_1",
                "chunk_text": "transformer attention mechanism multi-head self-attention",
                "section_title": "Method",
            },
            {
                "chunk_id": f"{paper_id}_2",
                "chunk_text": "dataset statistics baseline comparison",
                "section_title": "Experiments",
            },
        ],
    )

    hits = retrieval._hits_from_bm25(paper_id, "transformer attention", top_k=3)
    assert hits
    assert hits[0].chunk_id == f"{paper_id}_1"
    assert "transformer" in hits[0].chunk_text


def test_search_bm25_fallback_when_embedding_fails(rag_index_dir: Path):
    paper_id = "paper-fallback"
    _write_bm25_corpus(
        rag_index_dir,
        paper_id,
        [
            {
                "chunk_id": f"{paper_id}_0",
                "chunk_text": "neural network gradient descent optimization",
                "section_title": "Training",
            },
        ],
    )

    with patch(
        "services.retrieval._embed_query",
        new=AsyncMock(side_effect=RuntimeError("embed unavailable")),
    ):
        hits, mode = asyncio.run(
            retrieval.search(
                paper_id,
                "gradient descent",
                top_k=3,
                use_hybrid=True,
            )
        )

    assert mode == "bm25"
    assert len(hits) == 1
    assert hits[0].search_mode == "bm25"
    assert "gradient" in hits[0].chunk_text


def test_search_hybrid_uses_rrf_when_embedding_succeeds(rag_index_dir: Path):
    paper_id = "paper-hybrid"
    chunk_shared = f"{paper_id}_shared"
    chunk_vector_only = f"{paper_id}_vector"
    chunk_bm25_only = f"{paper_id}_bm25"

    _write_bm25_corpus(
        rag_index_dir,
        paper_id,
        [
            {
                "chunk_id": chunk_shared,
                "chunk_text": "shared chunk about retrieval fusion",
                "section_title": "Shared",
            },
            {
                "chunk_id": chunk_bm25_only,
                "chunk_text": "bm25 only lexical keyword match",
                "section_title": "BM25",
            },
        ],
    )

    vector_hits = [
        {
            "chunk_id": chunk_shared,
            "chunk_text": "shared chunk about retrieval fusion",
            "section_title": "Shared",
            "distance": 0.1,
            "paper_id": paper_id,
        },
        {
            "chunk_id": chunk_vector_only,
            "chunk_text": "vector only semantic embedding match",
            "section_title": "Vector",
            "distance": 0.2,
            "paper_id": paper_id,
        },
    ]

    with (
        patch(
            "services.retrieval._embed_query",
            new=AsyncMock(return_value=[0.1, 0.2, 0.3]),
        ),
        patch(
            "services.retrieval.index_store.vector_search",
            return_value=vector_hits,
        ),
    ):
        hits, mode = asyncio.run(
            retrieval.search(
                paper_id,
                "retrieval fusion keyword",
                top_k=3,
                use_hybrid=True,
            )
        )

    assert mode == "hybrid"
    assert hits
    assert all(isinstance(hit, RetrievalHit) for hit in hits)
    assert hits[0].chunk_id == chunk_shared
    assert hits[0].search_mode == "hybrid"


def test_search_does_not_leak_other_paper_results(rag_index_dir: Path):
    paper_a = "paper-a"
    paper_b = "paper-b"
    _write_bm25_corpus(
        rag_index_dir,
        paper_a,
        [
            {
                "chunk_id": f"{paper_a}_0",
                "chunk_text": "alpha unique terminology",
                "section_title": "A",
            },
        ],
    )
    _write_bm25_corpus(
        rag_index_dir,
        paper_b,
        [
            {
                "chunk_id": f"{paper_b}_0",
                "chunk_text": "beta unique terminology",
                "section_title": "B",
            },
        ],
    )

    hits, mode = asyncio.run(
        retrieval.search(
            paper_a,
            "beta unique",
            top_k=3,
            use_hybrid=False,
        )
    )

    assert mode == "bm25"
    assert all(hit.paper_id == paper_a for hit in hits)
    assert f"{paper_b}_0" not in {hit.chunk_id for hit in hits}
    assert all("beta" not in hit.chunk_text for hit in hits)


def test_rerank_boosts_experiment_chunk_for_dataset_query(rag_index_dir: Path):
    hits = [
        RetrievalHit(
            chunk_id="a",
            chunk_text="prompts relevant to the dataset, some datasets with blobby shapes",
            section_title="Method",
            page_start=2,
            score=1.0,
            search_mode="hybrid",
            paper_id="p",
        ),
        RetrievalHit(
            chunk_id="b",
            chunk_text="We evaluate on FLARE22 dataset and hip ultrasound data.",
            section_title="Experiments",
            page_start=4,
            score=0.95,
            search_mode="hybrid",
            paper_id="p",
        ),
    ]
    ranked = retrieval.rerank_hits_for_query(hits, "本文用的数据集")
    assert ranked[0].chunk_id == "b"


def test_hits_likely_relevant_detects_dataset_markers():
    hits = [
        RetrievalHit(
            chunk_id="b",
            chunk_text="Evaluation uses the FLARE22 benchmark.",
            section_title="Experiments",
            score=1.0,
            search_mode="hybrid",
            paper_id="p",
        ),
    ]
    assert retrieval.hits_likely_relevant("本文用的数据集", hits) is True
    assert retrieval.hits_likely_relevant("模型有几层？", hits) is True


def test_hits_likely_relevant_rejects_metrics_table_for_dataset_question():
    hits = [
        RetrievalHit(
            chunk_id="t",
            chunk_text="TABLE I IoU Dice liver kidney Mobile SAM",
            section_title="Results",
            score=1.0,
            search_mode="hybrid",
            paper_id="p",
        ),
    ]
    assert retrieval.hits_likely_relevant("本文用的数据集", hits) is False


def test_tokenize_handles_chinese_and_english():
    tokens = retrieval._tokenize("本文 dataset FLARE22")
    assert "dataset" in tokens
    assert "flare22" in tokens
    assert "本" in tokens
    assert "本文" in tokens


def test_search_use_hybrid_false_skips_embedding(rag_index_dir: Path):
    paper_id = "paper-bm25-only"
    _write_bm25_corpus(
        rag_index_dir,
        paper_id,
        [
            {
                "chunk_id": f"{paper_id}_0",
                "chunk_text": "convolutional neural network architecture",
                "section_title": "Model",
            },
        ],
    )

    embed_mock = AsyncMock(return_value=[0.5, 0.5])
    with patch("services.retrieval._embed_query", new=embed_mock):
        hits, mode = asyncio.run(
            retrieval.search(
                paper_id,
                "convolutional",
                top_k=2,
                use_hybrid=False,
            )
        )

    embed_mock.assert_not_called()
    assert mode == "bm25"
    assert len(hits) == 1
    assert hits[0].paper_id == paper_id
