"""Standard RAG: retrieve → prompt → LLM."""

from __future__ import annotations

import logging
from collections.abc import Iterator

from models.rag import AskRequest, AskResponse, RagSource, RetrievalHit
from services import index_store, llm, retrieval
from services.rag_prompts import NO_RETRIEVAL_ANSWER, SYSTEM_RAG, build_rag_user_message

_log = logging.getLogger("paperpilot.rag")


class PaperNotIndexedError(RuntimeError):
    """Raised when ask is requested before the paper index is ready."""


def _require_indexed(paper_id: str) -> None:
    status = index_store.get_status(paper_id)
    if not status.get("indexed"):
        raise PaperNotIndexedError(
            f"论文 {paper_id} 尚未建立 RAG 索引，请先完成上传与索引。"
        )


def _excerpt(text: str, max_len: int = 240) -> str:
    s = text.strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 1].rstrip() + "…"


def _hits_to_sources(hits: list[RetrievalHit]) -> list[RagSource]:
    return [
        RagSource(
            chunk_id=hit.chunk_id,
            section_title=hit.section_title,
            page_start=hit.page_start,
            page_end=hit.page_end,
            excerpt=_excerpt(hit.chunk_text),
        )
        for hit in hits
    ]


async def _retrieve(req: AskRequest) -> tuple[list[RetrievalHit], str]:
    return await retrieval.search(
        req.paper_id,
        req.query,
        req.top_k,
        use_hybrid=req.use_hybrid,
    )


def normalize_search_mode(search_mode: str) -> str:
    return "bm25" if search_mode == "bm25" else "hybrid"


def make_ask_response(
    req: AskRequest,
    hits: list[RetrievalHit],
    search_mode: str,
    answer: str,
) -> AskResponse:
    return AskResponse(
        query=req.query,
        answer=answer,
        sources=_hits_to_sources(hits),
        chunks_used=len(hits),
        search_mode=normalize_search_mode(search_mode),
    )


async def prepare_ask_context(
    req: AskRequest,
) -> tuple[list[RetrievalHit], str, str | None]:
    """Retrieve chunks; return user message when hits exist."""
    _require_indexed(req.paper_id)
    hits, search_mode = await _retrieve(req)
    if not hits:
        return hits, search_mode, None
    return hits, search_mode, build_rag_user_message(req.query, hits)


async def run_ask(req: AskRequest) -> AskResponse:
    """Retrieve relevant chunks and generate a grounded answer."""
    hits, search_mode, user_msg = await prepare_ask_context(req)
    if not hits:
        return AskResponse(
            query=req.query,
            answer=NO_RETRIEVAL_ANSWER,
            sources=[],
            chunks_used=0,
            search_mode=normalize_search_mode(search_mode),
        )

    answer = llm.chat_text(SYSTEM_RAG, user_msg or "")
    return make_ask_response(req, hits, search_mode, answer)


def iter_ask_answer(user_msg: str) -> Iterator[str]:
    """Stream LLM answer tokens for a prepared user message."""
    yield from llm.chat_text_stream(SYSTEM_RAG, user_msg)
