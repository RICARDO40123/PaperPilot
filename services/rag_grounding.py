"""Retrieval noise filtering and pre-generation grounding checks."""

from __future__ import annotations

import re
from dataclasses import dataclass

from models.rag import RetrievalHit
from services.rag_prompts import NO_GROUNDING_IN_EXCERPTS, NO_RETRIEVAL_ANSWER

_CITATION_LINE_RE = re.compile(r"^\[\d+\]\s", re.MULTILINE)

_NOISE_SECTION_TITLES = frozenset(
    {
        "references",
        "reference",
        "acknowledgment",
        "acknowledgement",
        "acknowledgments",
        "acknowledgements",
        "bibliography",
    }
)

_DATASET_STRONG_MARKERS = (
    "benchmark",
    "benchmarks",
    "training set",
    "test set",
    "validation set",
    "we use the",
    "we used the",
    "we evaluate",
    "we evaluated",
    "evaluated on",
    "experiments are conducted",
    "experiments were conducted",
    "we collect",
    "collected from",
    "publicly available",
    "CT scans",
    "MRI scans",
    "数据集",
    "公开数据集",
)

# 方法段常出现的泛化用词，不能单独当作「能回答用了哪些数据集」
_DATASET_WEAK_ONLY = (
    "the dataset",
    "a dataset",
    "this dataset",
    "our dataset",
    "relevant to the dataset",
    "some datasets",
)

_PROPER_NOUN_DATASET_RE = re.compile(
    r"\b[A-Z][A-Za-z0-9-]{2,}\d*\s+dataset\b"
)
_BENCHMARK_NAME_RE = re.compile(
    r"\b(?:FLARE|MSD|BraTS|ACDC|LiTS|Synapse|Decathlon)[A-Za-z0-9-]*\b",
    re.IGNORECASE,
)
_DATASET_SIZE_RE = re.compile(
    r"\b\d+\s+(?:annotated\s+)?(?:CT|MRI|ultrasound)\s+(?:scans|images)\b",
    re.IGNORECASE,
)


def _blob_has_named_dataset(blob: str) -> bool:
    if _PROPER_NOUN_DATASET_RE.search(blob):
        return True
    if _BENCHMARK_NAME_RE.search(blob):
        return True
    if _DATASET_SIZE_RE.search(blob):
        return True
    if re.search(r"\bultrasound\s+dataset\b", blob, re.IGNORECASE):
        return True
    return False

_LOSS_MARKERS = (
    "loss function",
    "loss term",
    "objective function",
    "cross-entropy",
    "dice loss",
    "focal loss",
    "bce loss",
    "损失函数",
    "优化目标",
)


@dataclass(frozen=True)
class GroundingCheck:
    ok: bool
    message: str = ""
    step_note: str = ""


def _question_kind(query: str) -> str | None:
    q_lower = query.lower()
    if any(t in query or t in q_lower for t in ("数据集", "数据", "benchmark", "dataset")):
        return "dataset"
    if any(t in query or t in q_lower for t in ("损失", "loss", "优化目标", "优化")):
        return "loss"
    if any(t in query or t in q_lower for t in ("公式", "equation")):
        return "equation"
    return None


def _citation_line_ratio(text: str) -> float:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return 0.0
    cite_lines = sum(1 for ln in lines if _CITATION_LINE_RE.match(ln))
    return cite_lines / len(lines)


def _is_title_author_block(text: str) -> bool:
    if len(text) > 900:
        return False
    lower = text.lower()
    comma_count = text.count(",")
    org_hits = sum(1 for kw in ("university", "institute", "department", "college") if kw in lower)
    if comma_count >= 4 and (org_hits >= 1 or "@" in lower):
        return True
    if len(text) < 450 and comma_count >= 3 and org_hits >= 1:
        if not any(kw in lower for kw in ("method", "experiment", "result", "abstract", "introduction", "table")):
            return True
    return False


def is_noise_chunk(hit: RetrievalHit) -> bool:
    section = (hit.section_title or "").strip().lower()
    if section in _NOISE_SECTION_TITLES:
        return True

    text = hit.chunk_text.strip()
    if not text:
        return True

    lower = text.lower()
    if "acknowledg" in lower and len(text) < 1200:
        return True

    if re.search(r"\breferences\b", lower):
        if _citation_line_ratio(text) >= 0.2 or "acknowledg" in lower:
            return True

    if _citation_line_ratio(text) >= 0.35:
        return True

    if _is_title_author_block(text):
        return True

    return False


def filter_noise_hits(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    return [hit for hit in hits if not is_noise_chunk(hit)]


def _blob_has_dataset_answer(blob: str) -> bool:
    """Require experiment-level dataset info, not generic 'dataset' in Method."""
    lower = blob.lower()
    if any(marker in lower for marker in _DATASET_STRONG_MARKERS):
        return True
    if _blob_has_named_dataset(blob):
        return True
    # 仅出现 dataset/datasets 等泛化词 → 不足以作答
    if any(w in lower for w in _DATASET_WEAK_ONLY):
        return False
    if re.search(r"\bdatasets?\b", lower):
        return False
    return False


def excerpts_support_query(query: str, hits: list[RetrievalHit]) -> bool:
    """Return True only when retrieved text plausibly contains an answer."""
    clean = filter_noise_hits(hits)
    if not clean:
        return False

    blob = " ".join(h.chunk_text.lower() for h in clean)
    kind = _question_kind(query)

    if kind == "dataset":
        return _blob_has_dataset_answer(blob)

    if kind == "loss":
        return any(marker in blob for marker in _LOSS_MARKERS)

    if kind == "equation":
        return any(
            marker in blob
            for marker in ("equation", "formula", "=", "公式", "式中", "where")
        )

    return True


def grounding_refusal_message(query: str) -> str:
    kind = _question_kind(query)
    if kind == "dataset":
        return (
            "根据提供的论文片段，摘录未提及实验所用数据集的名称或来源，无法据此作答。"
            "当前检索结果多为摘要、方法或参考文献，建议展开引用来源核对，或重新建立索引后再试。"
        )
    if kind == "loss":
        return (
            "根据提供的论文片段，摘录未出现损失函数或优化目标的明确表述，无法据此作答。"
        )
    return NO_GROUNDING_IN_EXCERPTS


def check_grounding(query: str, hits: list[RetrievalHit]) -> GroundingCheck:
    clean = filter_noise_hits(hits)
    if not clean:
        return GroundingCheck(
            ok=False,
            message=NO_RETRIEVAL_ANSWER,
            step_note="生成前检查：有效片段为空（多为参考文献/致谢等噪声）",
        )
    if not excerpts_support_query(query, clean):
        return GroundingCheck(
            ok=False,
            message=grounding_refusal_message(query),
            step_note="生成前检查：摘录中缺少回答问题所需的关键信息",
        )
    return GroundingCheck(ok=True)
