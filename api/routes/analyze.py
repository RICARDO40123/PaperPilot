"""Full-paper analysis (Qwen JSON) — sync, stream and async job API."""

import json
import logging
from collections.abc import Iterator
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from models.analysis import AnalyzeRequest, AnalyzeResponse
from models.analyze_job import AnalyzeJobStatusResponse, AnalyzeJobSubmitResponse
from services import llm
from services.analyze_pipeline import (
    SYSTEM_ANALYZE,
    build_analyze_user_message,
    parse_analyze_raw,
    run_analyze,
    TABLE_SYSTEM,
    build_table_user_message,
    extract_markdown_table,
    REVIEW_SYSTEM,
    build_review_user_message,
    PAPERNOTE_SYSTEM,
    build_papernote_user_message,
    extract_papernote_markdown,
)
from services.llm import LLMConfigError
from services.task_store import analyze_job_store, start_analyze_job
from models.review_api import ReviewRequest

router = APIRouter(tags=["analyze"])
_log = logging.getLogger("paperpilot.routes.analyze")


def _stream_event(payload: dict) -> bytes:
    return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")


@router.post("/analyze", response_model=AnalyzeResponse)
def post_analyze(body: AnalyzeRequest) -> AnalyzeResponse:
    try:
        return run_analyze(body)
    except LLMConfigError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@router.post("/analyze/stream")
def post_analyze_stream(body: AnalyzeRequest) -> StreamingResponse:
    def _gen() -> Iterator[bytes]:
        try:
            user_msg, excerpt_len, truncated, used_rag = build_analyze_user_message(body)
            pieces: list[str] = []
            for chunk in llm.chat_text_stream(SYSTEM_ANALYZE, user_msg):
                if not chunk:
                    continue
                pieces.append(chunk)
                yield _stream_event({"type": "delta", "text": chunk})
            parsed = parse_analyze_raw(
                "".join(pieces),
                body,
                excerpt_len,
                truncated,
                used_rag=used_rag,
            )
            yield _stream_event({"type": "final", "data": parsed.model_dump()})
        except Exception as e:  # noqa: BLE001
            _log.warning("/analyze/stream error: %s", e)
            yield _stream_event({"type": "error", "detail": str(e)})

    return StreamingResponse(_gen(), media_type="application/x-ndjson; charset=utf-8")


@router.post("/analyze/table/stream")
def post_analyze_table_stream(body: AnalyzeRequest) -> StreamingResponse:
    def _gen() -> Iterator[bytes]:
        try:
            user_msg, _excerpt, meta = build_table_user_message(body)
            pieces: list[str] = []
            for chunk in llm.chat_text_stream(TABLE_SYSTEM, user_msg):
                if not chunk:
                    continue
                pieces.append(chunk)
                yield _stream_event({"type": "delta", "text": chunk})
            table_md = extract_markdown_table("".join(pieces))
            yield _stream_event(
                {
                    "type": "final",
                    "data": {"table_markdown": table_md, **meta},
                }
            )
        except Exception as e:  # noqa: BLE001
            _log.warning("/analyze/table/stream error: %s", e)
            yield _stream_event({"type": "error", "detail": str(e)})

    return StreamingResponse(_gen(), media_type="application/x-ndjson; charset=utf-8")


@router.post("/review/stream")
def post_review_stream(body: ReviewRequest) -> StreamingResponse:
    def _gen() -> Iterator[bytes]:
        try:
            sources = body.sources()
            if len(sources) < 2:
                raise ValueError("至少需要 2 篇 PaperNote 笔记才能生成综合文献综述。")
            user_msg, meta = build_review_user_message(
                sources,
                paper_ids=body.paper_ids,
                paper_titles=body.paper_titles,
                use_rag=body.use_rag,
                rag_query=body.rag_query,
            )
            pieces: list[str] = []
            for chunk in llm.chat_text_stream(REVIEW_SYSTEM, user_msg):
                if not chunk:
                    continue
                pieces.append(chunk)
                yield _stream_event({"type": "delta", "text": chunk})
            review_md = "".join(pieces).strip()
            yield _stream_event(
                {"type": "final", "data": {"review_markdown": review_md, **meta}}
            )
        except Exception as e:  # noqa: BLE001
            _log.warning("/review/stream error: %s", e)
            yield _stream_event({"type": "error", "detail": str(e)})

    return StreamingResponse(_gen(), media_type="application/x-ndjson; charset=utf-8")


@router.post("/analyze/papernote/stream")
def post_analyze_papernote_stream(body: AnalyzeRequest) -> StreamingResponse:
    def _gen() -> Iterator[bytes]:
        try:
            user_msg, _excerpt, meta = build_papernote_user_message(body)
            pieces: list[str] = []
            for chunk in llm.chat_text_stream(PAPERNOTE_SYSTEM, user_msg):
                if not chunk:
                    continue
                pieces.append(chunk)
                yield _stream_event({"type": "delta", "text": chunk})
            note_md = extract_papernote_markdown("".join(pieces))
            yield _stream_event(
                {
                    "type": "final",
                    "data": {"papernote_markdown": note_md, **meta},
                }
            )
        except Exception as e:  # noqa: BLE001
            _log.warning("/analyze/papernote/stream error: %s", e)
            yield _stream_event({"type": "error", "detail": str(e)})

    return StreamingResponse(_gen(), media_type="application/x-ndjson; charset=utf-8")


@router.post("/analyze/submit", response_model=AnalyzeJobSubmitResponse)
def post_analyze_submit(body: AnalyzeRequest) -> AnalyzeJobSubmitResponse:
    analyze_job_store.cleanup()
    try:
        job_id = analyze_job_store.submit(body)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e
    start_analyze_job(job_id)
    return AnalyzeJobSubmitResponse(job_id=job_id)


@router.get("/analyze/job/{job_id}", response_model=AnalyzeJobStatusResponse)
def get_analyze_job(job_id: str) -> AnalyzeJobStatusResponse:
    analyze_job_store.cleanup()
    rec = analyze_job_store.get(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="任务不存在或已过期。")
    return AnalyzeJobStatusResponse(
        job_id=rec.job_id,
        status=rec.status,
        progress=rec.progress,
        error=rec.error,
        created_at=rec.created_at,
    )


@router.get("/analyze/result/{job_id}", response_model=AnalyzeResponse)
def get_analyze_result(job_id: str) -> AnalyzeResponse:
    analyze_job_store.cleanup()
    rec = analyze_job_store.get(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="任务不存在或已过期。")
    if rec.status == "failed":
        raise HTTPException(status_code=422, detail=rec.error or "分析失败")
    if rec.status != "done" or rec.result is None:
        raise HTTPException(
            status_code=409,
            detail=f"任务尚未完成，当前状态：{rec.status}",
        )
    return rec.result
