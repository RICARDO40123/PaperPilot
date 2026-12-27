"""Offline RAG evaluation: standard vs agentic vs optional truncate baseline.

Usage (from project root, paper must already be indexed):

    python scripts/eval_rag.py --paper-id <paper_id>
    python scripts/eval_rag.py --paper-id <paper_id> --baseline-truncate
    python scripts/eval_rag.py --paper-id <paper_id> --dry-run

Results are written to scripts/eval_results/eval_<paper_id>_<timestamp>.csv
for manual 1–5 scoring (human_score column).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

from models.rag import AskRequest
from services import index_store, llm
from services.agents.agentic_rag import run_agentic_ask
from services.rag_pipeline import PaperNotIndexedError, run_ask

DEFAULT_QUESTIONS = PROJECT_ROOT / "scripts" / "eval_questions.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "scripts" / "eval_results"
DEFAULT_TRUNCATE_CHARS = 14_000

SYSTEM_BASELINE = """你是学术论文阅读助手。用户提供的文本是论文正文的前一部分（可能不完整，后部内容未包含）。
请仅根据给定文本回答问题，使用简体中文。
若文本中无足够信息，请明确说明「根据提供的论文摘录，无法找到足够信息来回答该问题」，不要编造。"""

CSV_COLUMNS = [
    "run_id",
    "timestamp_utc",
    "paper_id",
    "question_id",
    "question",
    "category",
    "expected_type",
    "mode",
    "answer",
    "source_excerpts",
    "chunks_used",
    "search_mode",
    "retrieval_attempts",
    "reasoning_steps",
    "latency_ms",
    "error",
    "human_score",
    "reviewer_notes",
]


def load_questions(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"问题集不存在：{path}")

    items: list[dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {line_no} 行 JSON 无效：{exc}") from exc

        question = str(row.get("question") or row.get("query") or "").strip()
        if not question:
            raise ValueError(f"第 {line_no} 行缺少 question/query 字段")
        qid = str(row.get("id") or f"line_{line_no}").strip()
        items.append(
            {
                "id": qid,
                "question": question,
                "category": str(row.get("category") or "general"),
                "expected_type": str(row.get("expected_type") or "in_scope"),
            }
        )

    if len(items) < 1:
        raise ValueError(f"问题集为空：{path}")
    return items


def reconstruct_paper_text(paper_id: str) -> str:
    chunks = index_store.load_bm25_corpus(paper_id)
    if not chunks:
        return ""
    ordered = sorted(chunks, key=lambda c: int(c.get("chunk_index") or 0))
    return "\n\n".join(str(c.get("chunk_text") or "").strip() for c in ordered if c.get("chunk_text"))


def _sources_text(sources: list[Any]) -> str:
    parts: list[str] = []
    for src in sources:
        section = getattr(src, "section_title", None) or ""
        excerpt = getattr(src, "excerpt", None) or ""
        if section:
            parts.append(f"[{section}] {excerpt}")
        else:
            parts.append(excerpt)
    return " || ".join(parts)


def _safe_filename(paper_id: str) -> str:
    return re.sub(r"[^\w\-.]+", "_", paper_id)[:80]


async def _run_standard(req: AskRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp = await run_ask(req)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "answer": resp.answer,
            "source_excerpts": _sources_text(resp.sources),
            "chunks_used": resp.chunks_used,
            "search_mode": resp.search_mode,
            "retrieval_attempts": "",
            "reasoning_steps": "",
            "latency_ms": latency_ms,
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "answer": "",
            "source_excerpts": "",
            "chunks_used": 0,
            "search_mode": "",
            "retrieval_attempts": "",
            "reasoning_steps": "",
            "latency_ms": latency_ms,
            "error": str(exc),
        }


async def _run_agentic(req: AskRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp = await run_agentic_ask(req)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        steps = " | ".join(resp.reasoning_steps) if resp.reasoning_steps else ""
        return {
            "answer": resp.answer,
            "source_excerpts": _sources_text(resp.sources),
            "chunks_used": resp.chunks_used,
            "search_mode": resp.search_mode,
            "retrieval_attempts": resp.retrieval_attempts,
            "reasoning_steps": steps,
            "latency_ms": latency_ms,
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "answer": "",
            "source_excerpts": "",
            "chunks_used": 0,
            "search_mode": "",
            "retrieval_attempts": "",
            "reasoning_steps": "",
            "latency_ms": latency_ms,
            "error": str(exc),
        }


def _run_baseline_truncate(
    query: str,
    full_text: str,
    truncate_chars: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        cap = max(2000, min(truncate_chars, len(full_text)))
        excerpt = full_text[:cap].strip()
        truncated = len(full_text) > len(excerpt)
        hint = "（注意：仅提供论文开头部分）" if truncated else ""
        user_msg = f"用户问题：{query.strip()}\n\n论文正文摘录{hint}：\n{excerpt}"
        answer = llm.chat_text(SYSTEM_BASELINE, user_msg)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "answer": answer,
            "source_excerpts": f"[truncate:{cap}/{len(full_text)}]",
            "chunks_used": 0,
            "search_mode": "truncate",
            "retrieval_attempts": "",
            "reasoning_steps": "",
            "latency_ms": latency_ms,
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "answer": "",
            "source_excerpts": "",
            "chunks_used": 0,
            "search_mode": "truncate",
            "retrieval_attempts": "",
            "reasoning_steps": "",
            "latency_ms": latency_ms,
            "error": str(exc),
        }


def _build_row(
    *,
    run_id: str,
    timestamp_utc: str,
    paper_id: str,
    item: dict[str, Any],
    mode: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "timestamp_utc": timestamp_utc,
        "paper_id": paper_id,
        "question_id": item["id"],
        "question": item["question"],
        "category": item["category"],
        "expected_type": item["expected_type"],
        "mode": mode,
        "answer": result.get("answer", ""),
        "source_excerpts": result.get("source_excerpts", ""),
        "chunks_used": result.get("chunks_used", ""),
        "search_mode": result.get("search_mode", ""),
        "retrieval_attempts": result.get("retrieval_attempts", ""),
        "reasoning_steps": result.get("reasoning_steps", ""),
        "latency_ms": result.get("latency_ms", ""),
        "error": result.get("error", ""),
        "human_score": "",
        "reviewer_notes": "",
    }


async def run_eval(args: argparse.Namespace) -> Path:
    questions_path = Path(args.questions)
    if not questions_path.is_absolute():
        questions_path = PROJECT_ROOT / questions_path

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    questions = load_questions(questions_path)
    status = index_store.get_status(args.paper_id)
    if not status.get("indexed"):
        raise PaperNotIndexedError(
            f"论文 {args.paper_id} 尚未建立 RAG 索引（chunk_count=0）。"
            "请先在 Streamlit 上传 PDF 并完成索引，或确认 paper_id 正确。"
        )

    full_text = reconstruct_paper_text(args.paper_id)
    if args.baseline_truncate and len(full_text.strip()) < 20:
        raise ValueError(
            f"无法从索引重建论文正文（paper_id={args.paper_id}），截断基线需要 BM25 语料。"
        )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    timestamp_utc = datetime.now(timezone.utc).isoformat()
    out_name = f"eval_{_safe_filename(args.paper_id)}_{run_id}.csv"
    out_path = output_dir / out_name

    modes: list[str] = []
    if "standard" in args.modes:
        modes.append("standard")
    if "agentic" in args.modes:
        modes.append("agentic")
    if args.baseline_truncate:
        modes.append("baseline_truncate")

    if args.dry_run:
        print(f"[dry-run] paper_id={args.paper_id} indexed=True chunk_count={status.get('chunk_count')}")
        print(f"[dry-run] questions={len(questions)} modes={modes}")
        print(f"[dry-run] would write: {out_path}")
        return out_path

    rows: list[dict[str, Any]] = []
    req_defaults = {"paper_id": args.paper_id, "top_k": args.top_k, "use_hybrid": not args.bm25_only}

    for idx, item in enumerate(questions, start=1):
        print(f"[{idx}/{len(questions)}] {item['id']}: {item['question'][:60]}…")
        req = AskRequest(query=item["question"], **req_defaults)

        if "standard" in modes:
            print("  → standard")
            result = await _run_standard(req)
            rows.append(
                _build_row(
                    run_id=run_id,
                    timestamp_utc=timestamp_utc,
                    paper_id=args.paper_id,
                    item=item,
                    mode="standard",
                    result=result,
                )
            )

        if "agentic" in modes:
            print("  → agentic")
            result = await _run_agentic(req)
            rows.append(
                _build_row(
                    run_id=run_id,
                    timestamp_utc=timestamp_utc,
                    paper_id=args.paper_id,
                    item=item,
                    mode="agentic",
                    result=result,
                )
            )

        if "baseline_truncate" in modes:
            print("  → baseline_truncate")
            result = _run_baseline_truncate(
                item["question"],
                full_text,
                args.truncate_chars,
            )
            rows.append(
                _build_row(
                    run_id=run_id,
                    timestamp_utc=timestamp_utc,
                    paper_id=args.paper_id,
                    item=item,
                    mode="baseline_truncate",
                    result=result,
                )
            )

    with out_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    errors = sum(1 for r in rows if r.get("error"))
    print(f"\n完成：{len(rows)} 行 → {out_path}")
    print(f"问题数 {len(questions)}，模式 {modes}，错误 {errors}")
    print("请在 CSV 的 human_score 列填写 1–5 分（留空 reviewer_notes 可写备注）。")
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PaperPilot 离线 RAG 评估：对比 standard / agentic / 截断基线。",
    )
    parser.add_argument(
        "--paper-id",
        required=True,
        help="已索引论文的 paper_id（与 Streamlit 会话中一致）",
    )
    parser.add_argument(
        "--questions",
        default=str(DEFAULT_QUESTIONS.relative_to(PROJECT_ROOT)),
        help=f"问题集 JSONL 路径（默认 {DEFAULT_QUESTIONS.name}）",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR.relative_to(PROJECT_ROOT)),
        help="CSV 输出目录（默认 scripts/eval_results/）",
    )
    parser.add_argument(
        "--modes",
        default="standard,agentic",
        help="逗号分隔：standard,agentic（默认两者都跑）",
    )
    parser.add_argument(
        "--baseline-truncate",
        action="store_true",
        help="额外运行截断正文基线（模拟旧版 text[:cap] 问答，无检索）",
    )
    parser.add_argument(
        "--truncate-chars",
        type=int,
        default=DEFAULT_TRUNCATE_CHARS,
        help=f"截断基线最大字符数（默认 {DEFAULT_TRUNCATE_CHARS}）",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="检索 top_k（默认 5）",
    )
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="仅使用 BM25（关闭混合检索）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只校验 paper_id 与问题集，不调用 LLM",
    )
    args = parser.parse_args(argv)
    args.modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    valid = {"standard", "agentic"}
    unknown = set(args.modes) - valid
    if unknown:
        parser.error(f"未知 mode：{unknown}，可选 {valid}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        asyncio.run(run_eval(args))
    except PaperNotIndexedError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
