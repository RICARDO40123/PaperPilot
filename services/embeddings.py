"""Local BGE embedding helpers for RAG indexing and retrieval."""

from __future__ import annotations

import asyncio
import logging
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from services.rag_config import load_rag_config

_log = logging.getLogger("paperpilot.embeddings")

_QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


@lru_cache(maxsize=1)
def _load_model(model_path: str, device: str) -> SentenceTransformer:
    _log.info("Loading BGE model from %s on device=%s", model_path, device)
    model = SentenceTransformer(model_path, device=device)
    _log.info("BGE model ready (dimension=%s)", model.get_sentence_embedding_dimension())
    return model


def _get_model() -> SentenceTransformer:
    cfg = load_rag_config()
    device = "cuda" if _cuda_available() else "cpu"
    return _load_model(str(cfg.bge_model_path), device)


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def _encode_sync(texts: list[str], *, is_query: bool) -> list[list[float]]:
    if not texts:
        return []
    model = _get_model()
    payload = texts
    if is_query:
        payload = [f"{_QUERY_INSTRUCTION}{text}" for text in texts]
    vectors = model.encode(
        payload,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [vector.tolist() for vector in vectors]


def embed_passages(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    if not texts:
        return []
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        embeddings.extend(_encode_sync(batch, is_query=False))
    _log.info("Embedded %s passages", len(texts))
    return embeddings


def embed_query(query: str) -> list[float]:
    return _encode_sync([query], is_query=True)[0]


async def embed_passages_async(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    return await asyncio.to_thread(embed_passages, texts, batch_size)


async def embed_query_async(query: str) -> list[float]:
    return await asyncio.to_thread(embed_query, query)
