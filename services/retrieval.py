"""Hybrid retrieval: Chroma vector + BM25 with RRF fusion and BM25 fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

from rank_bm25 import BM25Okapi

from models.rag import RetrievalHit
from services import index_store
from services.rag_config import load_rag_config

_log = logging.getLogger("paperpilot.retrieval")

# Chinese topic -> English retrieval terms (rule-based, no LLM)
_QUERY_EXPAND_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("损失函数", "损失", "优化目标"), "loss function focal dice cross-entropy optimization objective"),
    (("数据集", "数据", "benchmark"), "experiments evaluation dataset benchmark we use evaluated training testing FLARE CT scans ultrasound"),
    (("实验", "实验设置", "实验配置"), "experiment experimental setup configuration metrics"),
    (("对比", "比较", "baseline"), "comparison baseline compared with versus"),
    (("方法", "模型结构", "架构"), "method approach architecture model structure"),
    (("指标", "评价", "评估"), "metric evaluation IoU dice accuracy"),
    (("公式", "equation"), "equation formula loss"),
)


def expand_query(query: str) -> str:
    """Append English synonyms for common Chinese academic questions."""
    cfg = load_rag_config()
    if not cfg.query_expand:
        return query.strip()

    base = query.strip()
    if not base:
        return base

    extras: list[str] = []
    lower = base.lower()
    for triggers, terms in _QUERY_EXPAND_RULES:
        if any(t in base for t in triggers):
            extras.append(terms)
    if any(c.isascii() and c.isalpha() for c in base):
        return base
    if extras:
        return f"{base} {' '.join(extras)}"
    return base


def _optional_page(value: object) -> int | None:
    if value in (None, "", 0, "0"):
        return None
    try:
        page = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return page if page > 0 else None


_LATIN_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")

_TOPIC_SECTION_HINTS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("数据集", "数据", "benchmark", "dataset"),
        ("experiment", "experiments", "evaluation", "dataset", "data", "实验", "评估", "数据"),
    ),
    (
        ("损失", "loss", "优化目标", "优化"),
        ("loss", "objective", "training", "method", "损失", "优化", "equation"),
    ),
    (
        ("实验", "实验设置", "指标"),
        ("experiment", "experimental", "results", "metric", "实验", "结果", "评估"),
    ),
)


def _tokenize(text: str) -> list[str]:
    """Tokenize mixed Chinese/English academic text for BM25."""
    lowered = text.lower()
    tokens: list[str] = []
    tokens.extend(_LATIN_TOKEN_RE.findall(lowered))
    cjk_chars = _CJK_CHAR_RE.findall(text)
    tokens.extend(cjk_chars)
    for i in range(len(cjk_chars) - 1):
        tokens.append(cjk_chars[i] + cjk_chars[i + 1])
    return tokens if tokens else list(lowered)


def rerank_hits_for_query(hits: list[RetrievalHit], query: str) -> list[RetrievalHit]:
    """Boost experiment/setup chunks for factual detail questions."""
    if not hits or not query.strip():
        return hits

    hints: list[str] = []
    q_lower = query.lower()
    is_dataset_q = any(
        t in query or t in q_lower for t in ("数据集", "数据", "benchmark", "dataset")
    )
    for triggers, terms in _TOPIC_SECTION_HINTS:
        if any(t in query or t in q_lower for t in triggers):
            hints.extend(terms)

    def boosted_score(hit: RetrievalHit) -> float:
        section = (hit.section_title or "").lower()
        head = hit.chunk_text[:480].lower()
        body = hit.chunk_text.lower()
        bonus = 0.0
        for hint in hints:
            h = hint.lower()
            if h in section:
                bonus += 0.15
            elif h in head:
                bonus += 0.08

        if is_dataset_q:
            if _EXPERIMENT_BODY_RE.search(body):
                bonus += 0.35
            page = hit.page_start or 0
            if page >= 3:
                bonus += 0.08
            elif page <= 2 and "dataset" in body and not _EXPERIMENT_BODY_RE.search(body):
                bonus -= 0.12

        return hit.score + bonus

    if not hints and not is_dataset_q:
        return hits

    return sorted(hits, key=boosted_score, reverse=True)


def _merge_hit_lists(primary: list[RetrievalHit], extra: list[RetrievalHit]) -> list[RetrievalHit]:
    by_id: dict[str, RetrievalHit] = {h.chunk_id: h for h in primary}
    for hit in extra:
        prev = by_id.get(hit.chunk_id)
        if prev is None:
            by_id[hit.chunk_id] = hit
        else:
            boosted = max(prev.score, hit.score) + 0.05
            by_id[hit.chunk_id] = prev.model_copy(update={"score": boosted})
    return sorted(by_id.values(), key=lambda h: h.score, reverse=True)


_EXPERIMENT_SUPPLEMENT_QUERY = (
    "experiments evaluation dataset benchmark training testing we used evaluated on FLARE CT scans"
)


def hits_likely_relevant(query: str, hits: list[RetrievalHit]) -> bool:
    """Strict lexical check aligned with pre-generation grounding."""
    from services.rag_grounding import excerpts_support_query

    return excerpts_support_query(query, hits)


_EXPERIMENT_BODY_RE = re.compile(
    r"(?:"
    r"\b(?:FLARE|MSD|BraTS|ACDC|LiTS)[A-Za-z0-9-]*\b|"
    r"\bwe (?:use|used|evaluate|evaluated on)\b|"
    r"\btraining (?:and|&)\s*testing\b|"
    r"\b\d+\s+(?:annotated\s+)?(?:CT|MRI|ultrasound)\s+(?:scans|images)\b|"
    r"\bbenchmark\b"
    r")",
    re.IGNORECASE,
)


def _is_detail_factual_query(query: str) -> bool:
    q = query.lower()
    triggers = (
        "数据集", "数据", "benchmark", "dataset",
        "损失", "loss", "实验设置", "超参数", "baseline", "对比",
    )
    return any(t in query or t in q for t in triggers)


def _candidate_k(top_k: int, query: str) -> int:
    if _is_detail_factual_query(query):
        return max(top_k * 5, 30)
    return max(top_k * 3, 20)


async def _embed_query(query: str) -> list[float]:
    from services import embeddings

    return await embeddings.embed_query_async(query)


def rrf_merge(ranked_id_lists: list[list[str]], *, k: int) -> dict[str, float]:
    """Reciprocal rank fusion: score(d) = sum 1 / (k + rank_i(d))."""
    scores: dict[str, float] = {}
    for ranked_ids in ranked_id_lists:
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def _chunk_lookup_from_corpus(corpus: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for item in corpus:
        chunk_id = item.get("chunk_id")
        if chunk_id:
            lookup[str(chunk_id)] = item
    return lookup


def _bm25_ranked_ids(paper_id: str, query: str, top_k: int) -> tuple[list[str], dict[str, float]]:
    corpus = index_store.load_bm25_corpus(paper_id)
    if not corpus:
        return [], {}

    tokenized_corpus = [_tokenize(str(item.get("chunk_text") or "")) for item in corpus]
    bm25 = BM25Okapi(tokenized_corpus)
    query_tokens = _tokenize(query)
    if not query_tokens:
        return [], {}

    scores = bm25.get_scores(query_tokens)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    ranked_ids: list[str] = []
    score_by_id: dict[str, float] = {}
    for idx in ranked_indices[:top_k]:
        chunk_id = str(corpus[idx].get("chunk_id") or "")
        if not chunk_id:
            continue
        ranked_ids.append(chunk_id)
        score_by_id[chunk_id] = float(scores[idx])
    return ranked_ids, score_by_id


def _hits_from_bm25(
    paper_id: str,
    query: str,
    top_k: int,
) -> list[RetrievalHit]:
    ranked_ids, score_by_id = _bm25_ranked_ids(paper_id, query, top_k)
    if not ranked_ids:
        return []

    lookup = _chunk_lookup_from_corpus(index_store.load_bm25_corpus(paper_id))
    hits: list[RetrievalHit] = []
    for chunk_id in ranked_ids:
        chunk = lookup.get(chunk_id)
        if not chunk:
            continue
        hits.append(
            RetrievalHit(
                chunk_id=chunk_id,
                chunk_text=str(chunk.get("chunk_text") or ""),
                section_title=(chunk.get("section_title") or None) or None,
                page_start=_optional_page(chunk.get("page_start")),
                page_end=_optional_page(chunk.get("page_end")),
                score=score_by_id.get(chunk_id, 0.0),
                search_mode="bm25",
                paper_id=paper_id,
            )
        )
    return hits


def _hits_from_hybrid(
    paper_id: str,
    query: str,
    query_embedding: list[float],
    top_k: int,
    *,
    rrf_k: int,
) -> list[RetrievalHit]:
    candidate_k = top_k
    vector_hits = index_store.vector_search(paper_id, query_embedding, candidate_k)
    bm25_ids, _ = _bm25_ranked_ids(paper_id, query, candidate_k)

    vector_ids = [str(hit["chunk_id"]) for hit in vector_hits if hit.get("chunk_id")]
    rrf_scores = rrf_merge([vector_ids, bm25_ids], k=rrf_k)
    if not rrf_scores:
        return []

    corpus_lookup = _chunk_lookup_from_corpus(index_store.load_bm25_corpus(paper_id))
    for hit in vector_hits:
        chunk_id = str(hit.get("chunk_id") or "")
        if chunk_id and chunk_id not in corpus_lookup:
            corpus_lookup[chunk_id] = {
                "chunk_id": chunk_id,
                "chunk_text": hit.get("chunk_text") or "",
                "section_title": hit.get("section_title") or "",
                "page_start": hit.get("page_start"),
                "page_end": hit.get("page_end"),
            }

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    hits: list[RetrievalHit] = []
    for chunk_id in sorted_ids:
        chunk = corpus_lookup.get(chunk_id)
        if not chunk:
            continue
        hits.append(
            RetrievalHit(
                chunk_id=chunk_id,
                chunk_text=str(chunk.get("chunk_text") or ""),
                section_title=(chunk.get("section_title") or None) or None,
                page_start=_optional_page(chunk.get("page_start")),
                page_end=_optional_page(chunk.get("page_end")),
                score=rrf_scores[chunk_id],
                search_mode="hybrid",
                paper_id=paper_id,
            )
        )
    return hits


def _finalize_hits(
    hits: list[RetrievalHit],
    query: str,
    top_k: int,
) -> list[RetrievalHit]:
    from services.rag_grounding import filter_noise_hits

    filtered = filter_noise_hits(hits)
    pool = filtered if filtered else hits
    ranked = rerank_hits_for_query(pool, query)
    return ranked[:top_k]


async def search(
    paper_id: str,
    query: str,
    top_k: int | None = None,
    *,
    use_hybrid: bool = True,
) -> tuple[list[RetrievalHit], str]:
    """Search indexed chunks for a paper. Returns hits and effective search_mode."""
    cfg = load_rag_config()
    effective_top_k = top_k if top_k is not None else cfg.top_k
    effective_top_k = max(1, min(effective_top_k, 20))
    fetch_k = _candidate_k(effective_top_k, query)

    if not query.strip():
        return [], "bm25"

    search_query = expand_query(query)
    is_dataset_q = any(
        t in query for t in ("数据集", "数据", "benchmark", "dataset")
    ) or any(t in query.lower() for t in ("dataset", "benchmark"))

    if not use_hybrid:
        bm25_only = _hits_from_bm25(paper_id, search_query, fetch_k)
        if is_dataset_q:
            bm25_only = _merge_hit_lists(
                bm25_only,
                _hits_from_bm25(paper_id, _EXPERIMENT_SUPPLEMENT_QUERY, fetch_k),
            )
        return _finalize_hits(bm25_only, query, effective_top_k), "bm25"

    try:
        query_embedding = await _embed_query(search_query)
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "Query embedding failed for paper_id=%s, falling back to BM25: %s",
            paper_id,
            exc,
        )
        bm25_fallback = _hits_from_bm25(paper_id, search_query, fetch_k)
        return _finalize_hits(bm25_fallback, query, effective_top_k), "bm25"

    hits = _hits_from_hybrid(
        paper_id,
        search_query,
        query_embedding,
        fetch_k,
        rrf_k=cfg.rrf_k,
    )
    if is_dataset_q and hits:
        hits = _merge_hit_lists(
            hits,
            _hits_from_bm25(paper_id, _EXPERIMENT_SUPPLEMENT_QUERY, fetch_k),
        )
    if hits:
        return _finalize_hits(hits, query, effective_top_k), "hybrid"

    bm25_hits = _hits_from_bm25(paper_id, search_query, fetch_k)
    if bm25_hits:
        return _finalize_hits(bm25_hits, query, effective_top_k), "bm25"
    return [], "hybrid"


async def search_multi(
    paper_ids: list[str],
    query: str,
    top_k_per_paper: int = 3,
    *,
    use_hybrid: bool = True,
) -> list[RetrievalHit]:
    """Search multiple papers; merge hits sorted by score (each paper at least considered)."""
    if not paper_ids:
        return []
    per_k = max(1, min(top_k_per_paper, 10))
    merged: list[RetrievalHit] = []
    for paper_id in paper_ids:
        if not paper_id:
            continue
        hits, _mode = await search(paper_id, query, per_k, use_hybrid=use_hybrid)
        merged.extend(hits)
    merged.sort(key=lambda h: h.score, reverse=True)
    return merged


def search_multi_sync(
    paper_ids: list[str],
    query: str,
    top_k_per_paper: int = 3,
    *,
    use_hybrid: bool = True,
) -> list[RetrievalHit]:
    import asyncio

    return asyncio.run(
        search_multi(paper_ids, query, top_k_per_paper, use_hybrid=use_hybrid)
    )


def search_sync(
    paper_id: str,
    query: str,
    top_k: int | None = None,
    *,
    use_hybrid: bool = True,
) -> tuple[list[RetrievalHit], str]:
    """Synchronous wrapper for pipelines running outside an event loop."""
    import asyncio

    return asyncio.run(
        search(paper_id, query, top_k, use_hybrid=use_hybrid)
    )
