"""Download BAAI/bge-small-zh-v1.5 into PaperPilot models/ for local embeddings."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "BAAI/bge-small-zh-v1.5"
OUTPUT_DIR = PROJECT_ROOT / "data" / "embeddings" / "bge-small-zh-v1.5"


def _download_via_modelscope() -> Path:
    from modelscope import snapshot_download

    # local_dir：直接落到目标目录，避免 cache_dir 产生 BAAI/BAAI 嵌套
    path = snapshot_download(MODEL_ID, local_dir=str(OUTPUT_DIR))
    resolved = Path(path).resolve()
    # ModelScope 可能返回 v1___5 实体目录或符号链接
    if _dir_has_weights(resolved):
        return resolved
    alt = resolved.parent / "bge-small-zh-v1___5"
    if _dir_has_weights(alt):
        return alt.resolve()
    return resolved


def _download_via_huggingface() -> None:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from sentence_transformers import SentenceTransformer

    print(f"Downloading {MODEL_ID} (HF_ENDPOINT={os.environ.get('HF_ENDPOINT')})...")
    model = SentenceTransformer(MODEL_ID)
    dim = model.get_sentence_embedding_dimension()
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(OUTPUT_DIR))
    print(f"Saved to {OUTPUT_DIR}")
    print(f"Embedding dimension: {dim}")


def _dir_has_weights(path: Path) -> bool:
    return path.is_dir() and (
        (path / "model.safetensors").is_file() or (path / "pytorch_model.bin").is_file()
    )


def main() -> None:
    OUTPUT_DIR.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"Downloading {MODEL_ID} via ModelScope...")
        saved = _download_via_modelscope()
        print(f"Saved to {saved}")
        if _dir_has_weights(OUTPUT_DIR.resolve()):
            print(f"Standard path ready: {OUTPUT_DIR}")
        elif saved != OUTPUT_DIR.resolve():
            print(
                f"Note: weights at {saved}; rag_config auto-detects this path."
            )
        return
    except ImportError:
        print("modelscope 未安装，尝试 HuggingFace / sentence-transformers...")
    except Exception as exc:
        print(f"ModelScope 下载失败 ({exc})，尝试 HuggingFace...")

    try:
        from sentence_transformers import SentenceTransformer  # noqa: F401
    except ImportError as exc:
        print(
            "未安装 sentence-transformers，请先执行：pip install -r requirements.txt",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    try:
        _download_via_huggingface()
    except Exception as exc:
        print(
            "HuggingFace 下载也失败。可手动用 ModelScope：\n"
            "  pip install modelscope\n"
            f"  python -c \"from modelscope import snapshot_download;"
            f" snapshot_download('{MODEL_ID}', local_dir=r'{OUTPUT_DIR}')\"",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
