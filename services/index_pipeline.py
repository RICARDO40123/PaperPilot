"""Index orchestration: delete → chunk → embed → upsert."""

from __future__ import annotations

import logging

from models.rag import IndexStats, PageOffset
from services import embeddings, index_store
from services.chunking import chunk_paper
from services.page_map import attach_page_numbers

_log = logging.getLogger("paperpilot.index_pipeline")


def run_index(
    paper_id: str,
    full_text: str,
    *,
    title: str = "",
    page_offsets: list[PageOffset] | None = None,
) -> IndexStats:
    stats = IndexStats()
    try:
        index_store.delete_by_paper(paper_id)
        chunks = chunk_paper(full_text, paper_id, title=title)
        if page_offsets:
            chunks = attach_page_numbers(chunks, full_text, page_offsets)
        stats.chunks_created = len(chunks)
        if not chunks:
            _log.warning("No chunks created for paper_id=%s", paper_id)
            return stats

        texts = [chunk.text for chunk in chunks]
        vectors = embeddings.embed_passages(texts)
        stats.embeddings_generated = len(vectors)
        if len(vectors) != len(chunks):
            stats.errors = 1
            return stats

        indexed = index_store.upsert_chunks(paper_id, chunks, vectors)
        stats.chunks_indexed = indexed
        _log.info(
            "Indexed paper_id=%s chunks_created=%s chunks_indexed=%s",
            paper_id,
            stats.chunks_created,
            stats.chunks_indexed,
        )
        return stats
    except Exception as exc:  # noqa: BLE001
        _log.exception("Index pipeline failed for paper_id=%s: %s", paper_id, exc)
        stats.errors = 1
        raise
