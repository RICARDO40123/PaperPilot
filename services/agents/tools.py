"""Retrieval tool for agentic RAG."""

from __future__ import annotations

from models.rag import RetrievalHit
from services import retrieval


async def retrieve_chunks(
    paper_id: str,
    query: str,
    *,
    top_k: int,
    use_hybrid: bool,
) -> tuple[list[RetrievalHit], str]:
    return await retrieval.search(
        paper_id,
        query,
        top_k,
        use_hybrid=use_hybrid,
    )
