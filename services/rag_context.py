"""Build LLM context from RAG retrieval for reading / analyze pipelines."""

from __future__ import annotations

from models.intent import StructuredReadingIntent
from models.rag import RagSource, RetrievalHit
from services import index_store, retrieval
from services.rag_config import load_rag_config


def build_retrieval_query_from_intent(intent: StructuredReadingIntent) -> str:
    parts = [
        intent.motivation,
        *intent.desired_outcomes,
        *intent.information_gaps,
        *intent.open_questions,
    ]
    return " ".join(part.strip() for part in parts if part and part.strip())


def build_analyze_query(full_text: str, title: str = "") -> str:
    prefix = (full_text or "").strip()[:500]
    keywords = "method experiment dataset evaluation results comparison limitations"
    return " ".join(part for part in (title.strip(), prefix, keywords) if part)


def hits_to_context_block(hits: list[RetrievalHit], *, label: str = "检索片段") -> str:
    if not hits:
        return ""
    blocks: list[str] = []
    for index, hit in enumerate(hits, start=1):
        section = hit.section_title or "未知章节"
        page_hint = _format_page_hint(hit.page_start, hit.page_end)
        blocks.append(
            f"--- {label} {index} ({section}{page_hint}, {hit.chunk_id}) ---\n"
            f"{hit.chunk_text.strip()}"
        )
    return "\n\n".join(blocks)


def _format_page_hint(page_start: int | None, page_end: int | None) -> str:
    if not page_start:
        return ""
    if page_end and page_end != page_start:
        return f" · 第{page_start}-{page_end}页"
    return f" · 第{page_start}页"


def hits_to_sources(hits: list[RetrievalHit], *, excerpt_len: int = 240) -> list[RagSource]:
    sources: list[RagSource] = []
    for hit in hits:
        text = hit.chunk_text.strip()
        if len(text) > excerpt_len:
            excerpt = text[: excerpt_len - 1].rstrip() + "…"
        else:
            excerpt = text
        sources.append(
            RagSource(
                chunk_id=hit.chunk_id,
                section_title=hit.section_title,
                page_start=hit.page_start,
                page_end=hit.page_end,
                excerpt=excerpt,
            )
        )
    return sources


def build_context_from_intent(
    paper_id: str,
    intent: StructuredReadingIntent,
    top_k: int | None = None,
) -> tuple[str, list[RetrievalHit], str]:
    if not paper_id or not index_store.get_status(paper_id).get("indexed"):
        return "", [], ""

    cfg = load_rag_config()
    effective_top_k = top_k if top_k is not None else cfg.reading_rag_top_k
    query = build_retrieval_query_from_intent(intent)
    if not query.strip():
        query = intent.motivation.strip() or "paper method experiment results"
    hits, mode = retrieval.search_sync(paper_id, query, effective_top_k)
    if not hits:
        return "", [], mode
    return hits_to_context_block(hits, label="论文片段"), hits, mode


def build_analyze_context(
    paper_id: str,
    full_text: str,
    max_input_chars: int,
    *,
    title: str = "",
    top_k: int | None = None,
) -> tuple[str, list[RetrievalHit], str, bool]:
    """Return excerpt/context, hits, search mode, and whether RAG was used."""
    raw = full_text or ""
    if len(raw.strip()) < 20:
        raise ValueError("论文文本过短，请先抽取正文。")

    cfg = load_rag_config()
    effective_top_k = top_k if top_k is not None else cfg.analyze_rag_top_k

    if paper_id and index_store.get_status(paper_id).get("indexed"):
        query = build_analyze_query(raw, title)
        hits, mode = retrieval.search_sync(paper_id, query, effective_top_k)
        if hits:
            return hits_to_context_block(hits, label="论文片段"), hits, mode, True

    cap = max(2000, min(max_input_chars, len(raw)))
    excerpt = raw[:cap].strip()
    return excerpt, [], "", False
