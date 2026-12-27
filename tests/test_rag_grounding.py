"""Tests for retrieval noise filtering and grounding checks."""

from __future__ import annotations

from models.rag import RetrievalHit
from services.rag_grounding import (
    check_grounding,
    excerpts_support_query,
    filter_noise_hits,
    is_noise_chunk,
)


def _hit(text: str, *, section: str | None = None, chunk_id: str = "x") -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        chunk_text=text,
        section_title=section,
        score=1.0,
        search_mode="hybrid",
        paper_id="p",
    )


def test_is_noise_chunk_detects_references_and_acknowledgements():
    assert is_noise_chunk(_hit("[1] Author et al., arxiv 2023\n[2] Another paper", section="References"))
    assert is_noise_chunk(_hit("ACKNOWLEDGMENTS\nSupported by funding from TD Ready Health."))


def test_filter_noise_hits_removes_title_author_block():
    hits = [
        _hit(
            "Semantic AutoSAM: Self-Prompting Segment Anything Model\n"
            "Assefa S. Wahd, University A, B, C, D, E",
            chunk_id="title",
        ),
        _hit("We evaluate on the FLARE22 dataset for abdominal segmentation.", chunk_id="exp"),
    ]
    filtered = filter_noise_hits(hits)
    assert len(filtered) == 1
    assert filtered[0].chunk_id == "exp"


def test_dataset_query_rejects_table_metrics_without_dataset_terms():
    hits = [
        _hit(
            "TABLE I. IoU and Dice scores for liver and right kidney compared with Mobile SAM.",
            section="Results",
        )
    ]
    assert excerpts_support_query("本文用的数据集", hits) is False
    result = check_grounding("本文用的数据集", hits)
    assert result.ok is False
    assert "数据集" in result.message


def test_dataset_query_rejects_generic_dataset_mention_in_method():
    """Matches user's case: fragment mentions 'dataset' in Method but no names."""
    hits = [
        _hit(
            "prompts that are relevant to the dataset. For example, some datasets with blobby shapes",
            section="Method",
        ),
        _hit(
            "Semantic AutoSAM: Self-Prompting Segment Anything Model for Medical Images",
            chunk_id="title",
        ),
    ]
    assert excerpts_support_query("本文使用哪些数据集", hits) is False
    assert check_grounding("本文使用哪些数据集", hits).ok is False


def test_dataset_query_accepts_explicit_dataset_mention():
    hits = [_hit("Experiments use the FLARE22 benchmark and a hip ultrasound dataset.")]
    assert excerpts_support_query("本文用的数据集", hits) is True
    assert check_grounding("本文用的数据集", hits).ok is True
