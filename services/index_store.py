"""Chroma vector store + BM25 corpus files for per-paper RAG indexing."""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb

from models.rag import PaperChunk
from services.rag_config import load_rag_config

_log = logging.getLogger("paperpilot.index_store")

_COLLECTION_NAME = "paperpilot_chunks"
_lock = threading.Lock()
_client: chromadb.PersistentClient | None = None
_collection: Any | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _chroma_dir() -> Path:
    cfg = load_rag_config()
    path = cfg.index_dir / "chroma"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _bm25_dir() -> Path:
    cfg = load_rag_config()
    path = cfg.index_dir / "bm25"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _bm25_path(paper_id: str) -> Path:
    safe_id = paper_id.replace("/", "_").replace("\\", "_")
    return _bm25_dir() / f"{safe_id}.json"


def _get_collection():
    global _client, _collection
    with _lock:
        if _collection is None:
            _client = chromadb.PersistentClient(path=str(_chroma_dir()))
            _collection = _client.get_or_create_collection(
                name=_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return _collection


def delete_by_paper(paper_id: str) -> None:
    collection = _get_collection()
    try:
        collection.delete(where={"paper_id": paper_id})
    except Exception as exc:  # noqa: BLE001
        _log.warning("Chroma delete failed for paper_id=%s: %s", paper_id, exc)

    bm25_file = _bm25_path(paper_id)
    if bm25_file.is_file():
        bm25_file.unlink(missing_ok=True)


def _write_bm25_corpus(paper_id: str, chunks: list[PaperChunk]) -> None:
    payload = {
        "paper_id": paper_id,
        "updated_at": _utc_now_iso(),
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.metadata.chunk_index,
                "chunk_text": chunk.text,
                "section_title": chunk.metadata.section_title or "",
                "page_start": chunk.metadata.page_start,
                "page_end": chunk.metadata.page_end,
            }
            for chunk in chunks
        ],
    }
    path = _bm25_path(paper_id)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def upsert_chunks(
    paper_id: str,
    chunks: list[PaperChunk],
    embeddings: list[list[float]],
) -> int:
    if not chunks:
        return 0
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Embedding count mismatch: {len(embeddings)} embeddings for {len(chunks)} chunks"
        )

    collection = _get_collection()
    ids = [chunk.chunk_id for chunk in chunks]
    documents = [chunk.text for chunk in chunks]
    metadatas = [
        {
            "paper_id": paper_id,
            "chunk_index": int(chunk.metadata.chunk_index),
            "section_title": chunk.metadata.section_title or "",
            "start_char": int(chunk.metadata.start_char),
            "end_char": int(chunk.metadata.end_char),
            "page_start": chunk.metadata.page_start or 0,
            "page_end": chunk.metadata.page_end or 0,
        }
        for chunk in chunks
    ]

    batch_size = 100
    indexed = 0
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )
        indexed += end - start

    _write_bm25_corpus(paper_id, chunks)
    _log.info("Upserted %s chunks for paper_id=%s", indexed, paper_id)
    return indexed


def get_status(paper_id: str) -> dict[str, Any]:
    collection = _get_collection()
    try:
        result = collection.get(where={"paper_id": paper_id}, include=[])
        chunk_count = len(result.get("ids") or [])
    except Exception as exc:  # noqa: BLE001
        _log.warning("Chroma status query failed for paper_id=%s: %s", paper_id, exc)
        chunk_count = 0

    return {
        "paper_id": paper_id,
        "indexed": chunk_count > 0,
        "chunk_count": chunk_count,
    }


def load_bm25_corpus(paper_id: str) -> list[dict[str, Any]]:
    path = _bm25_path(paper_id)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    chunks = data.get("chunks") or []
    return chunks if isinstance(chunks, list) else []


def vector_search(
    paper_id: str,
    query_embedding: list[float],
    top_k: int,
) -> list[dict[str, Any]]:
    """Return vector hits ordered by similarity (best first)."""
    if top_k <= 0 or not query_embedding:
        return []

    collection = _get_collection()
    try:
        raw = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"paper_id": paper_id},
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:  # noqa: BLE001
        _log.warning("Vector search failed for paper_id=%s: %s", paper_id, exc)
        return []

    ids = (raw.get("ids") or [[]])[0]
    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    hits: list[dict[str, Any]] = []
    for i, chunk_id in enumerate(ids):
        if not chunk_id:
            continue
        meta = metadatas[i] if i < len(metadatas) else {}
        doc = documents[i] if i < len(documents) else ""
        dist = distances[i] if i < len(distances) else 0.0
        hits.append(
            {
                "chunk_id": chunk_id,
                "chunk_text": doc or "",
                "section_title": meta.get("section_title") or "",
                "page_start": meta.get("page_start") or None,
                "page_end": meta.get("page_end") or None,
                "distance": float(dist),
                "paper_id": paper_id,
            }
        )
    return hits
