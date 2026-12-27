"""RAG-related configuration from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


# 标准落盘位置（与 Python 包 models/ 分离，避免和 Pydantic 模型目录混用）
_BGE_MODEL_DEFAULT = "data/embeddings/bge-small-zh-v1.5"

# 旧路径 / ModelScope 遗留（仅自动探测兼容）
_BGE_MODEL_LEGACY = (
    "models/BAAI/bge-small-zh-v1.5",
    "models/BAAI/bge-small-zh-v1___5",
    "models/BAAI/BAAI/bge-small-zh-v1.5",
    "models/BAAI/BAAI/bge-small-zh-v1___5",
    "models/bge-small-zh-v1.5",
)


def _bge_model_ready(path: Path) -> bool:
    check = path.resolve() if path.exists() else path
    return (check / "config.json").is_file() and (
        (check / "model.safetensors").is_file() or (check / "pytorch_model.bin").is_file()
    )


def resolve_bge_model_path(root: Path | None = None) -> Path:
    """Resolve BGE directory: BGE_MODEL_PATH env > auto-detect > default."""
    root = root or _project_root()
    explicit = os.getenv("BGE_MODEL_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        p = p if p.is_absolute() else root / p
        if _bge_model_ready(p):
            return p
    for rel in (_BGE_MODEL_DEFAULT, *_BGE_MODEL_LEGACY):
        candidate = root / rel
        if _bge_model_ready(candidate):
            return candidate
    if explicit:
        return Path(explicit) if Path(explicit).is_absolute() else root / explicit
    return root / _BGE_MODEL_DEFAULT


@dataclass(frozen=True)
class RagConfig:
    index_dir: Path
    chunk_size: int
    chunk_overlap: int
    min_chunk_size: int
    top_k: int
    use_hybrid: bool
    embedding_backend: str
    bge_model_path: Path
    max_concurrent_index: int
    agentic_max_retrieval_attempts: int
    agentic_guardrail_threshold: int
    rrf_k: int
    reading_rag_top_k: int
    analyze_rag_top_k: int
    rag_debug: bool
    query_expand: bool
    review_rag_enabled: bool
    review_rag_top_k_per_paper: int


def load_rag_config() -> RagConfig:
    root = _project_root()
    index_dir = Path(os.getenv("RAG_INDEX_DIR", "data/rag_index").strip() or "data/rag_index")
    if not index_dir.is_absolute():
        index_dir = root / index_dir

    bge_path = resolve_bge_model_path(root)

    return RagConfig(
        index_dir=index_dir,
        chunk_size=_env_int("RAG_CHUNK_SIZE", 600),
        chunk_overlap=_env_int("RAG_CHUNK_OVERLAP", 100),
        min_chunk_size=_env_int("RAG_MIN_CHUNK_SIZE", 100),
        top_k=_env_int("RAG_TOP_K", 8),
        use_hybrid=_env_bool("RAG_USE_HYBRID", True),
        embedding_backend=os.getenv("EMBEDDING_BACKEND", "bge").strip().lower() or "bge",
        bge_model_path=bge_path,
        max_concurrent_index=_env_int("MAX_CONCURRENT_INDEX", 1),
        agentic_max_retrieval_attempts=_env_int("AGENTIC_MAX_RETRIEVAL_ATTEMPTS", 2),
        agentic_guardrail_threshold=_env_int("AGENTIC_GUARDRAIL_THRESHOLD", 60),
        rrf_k=_env_int("RAG_RRF_K", 60),
        reading_rag_top_k=_env_int("READING_RAG_TOP_K", 6),
        analyze_rag_top_k=_env_int("ANALYZE_RAG_TOP_K", 10),
        rag_debug=_env_bool("RAG_DEBUG", False),
        query_expand=_env_bool("RAG_QUERY_EXPAND", True),
        review_rag_enabled=_env_bool("REVIEW_RAG_ENABLED", False),
        review_rag_top_k_per_paper=_env_int("REVIEW_RAG_TOP_K_PER_PAPER", 3),
    )
