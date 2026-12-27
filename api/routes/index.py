"""RAG index submit / status API."""

import logging

from fastapi import APIRouter, HTTPException, Query

from models.rag import (
    DebugSearchHit,
    DebugSearchResponse,
    IndexJobStatusResponse,
    IndexJobSubmitResponse,
    IndexSubmitRequest,
    PaperIndexStatusResponse,
)
from services import index_store, retrieval
from services.rag_config import load_rag_config
from services.task_store import index_job_store, start_index_job

router = APIRouter(prefix="/index", tags=["index"])
_log = logging.getLogger("paperpilot.routes.index")


def _ensure_index_dependencies() -> None:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError as e:
        raise HTTPException(
            status_code=503,
            detail=(
                "未安装 sentence-transformers，RAG 索引无法运行。"
                "请在启动 uvicorn 的同一 Python 环境中执行：pip install -r requirements.txt"
            ),
        ) from e

    from services.rag_config import resolve_bge_model_path

    model_dir = resolve_bge_model_path()
    if not (model_dir / "config.json").is_file():
        raise HTTPException(
            status_code=503,
            detail=(
                f"本地 BGE 模型未就绪（{model_dir}）。"
                "请运行：python scripts/download_bge_model.py"
            ),
        )


@router.post("/submit", response_model=IndexJobSubmitResponse)
def post_index_submit(body: IndexSubmitRequest) -> IndexJobSubmitResponse:
    _ensure_index_dependencies()
    index_job_store.cleanup()
    try:
        job_id = index_job_store.submit(body)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e
    start_index_job(job_id)
    return IndexJobSubmitResponse(job_id=job_id)


@router.get("/job/{job_id}", response_model=IndexJobStatusResponse)
def get_index_job(job_id: str) -> IndexJobStatusResponse:
    index_job_store.cleanup()
    rec = index_job_store.get(job_id)
    if not rec:
        raise HTTPException(status_code=404, detail="任务不存在或已过期。")
    return IndexJobStatusResponse(
        job_id=rec.job_id,
        paper_id=rec.request.paper_id,
        status=rec.status,
        progress=rec.progress,
        error=rec.error,
        stats=rec.stats,
        created_at=rec.created_at,
    )


@router.get("/status/{paper_id}", response_model=PaperIndexStatusResponse)
def get_paper_index_status(paper_id: str) -> PaperIndexStatusResponse:
    index_job_store.cleanup()
    store_status = index_store.get_status(paper_id)
    latest_job = index_job_store.latest_for_paper(paper_id)
    job_status = "none"
    if latest_job and latest_job.status in ("queued", "running", "done", "failed"):
        job_status = latest_job.status
    return PaperIndexStatusResponse(
        paper_id=paper_id,
        indexed=bool(store_status.get("indexed")),
        chunk_count=int(store_status.get("chunk_count") or 0),
        job_status=job_status,
    )


@router.get("/debug/search", response_model=DebugSearchResponse)
async def get_debug_search(
    paper_id: str = Query(..., min_length=1, max_length=128),
    q: str = Query(..., min_length=1, max_length=2000),
    top_k: int = Query(default=8, ge=1, le=20),
    use_hybrid: bool = Query(default=True),
) -> DebugSearchResponse:
    if not load_rag_config().rag_debug:
        raise HTTPException(status_code=404, detail="RAG 调试接口未启用（设置 RAG_DEBUG=true）。")

    status = index_store.get_status(paper_id)
    if not status.get("indexed"):
        raise HTTPException(status_code=404, detail=f"论文 {paper_id} 尚未建立索引。")

    expanded = retrieval.expand_query(q)
    hits, search_mode = await retrieval.search(
        paper_id,
        q,
        top_k,
        use_hybrid=use_hybrid,
    )
    preview_len = 400
    return DebugSearchResponse(
        paper_id=paper_id,
        query=q,
        expanded_query=expanded if expanded != q.strip() else "",
        search_mode="bm25" if search_mode == "bm25" else "hybrid",
        hits=[
            DebugSearchHit(
                chunk_id=hit.chunk_id,
                score=hit.score,
                section_title=hit.section_title,
                page_start=hit.page_start,
                page_end=hit.page_end,
                text_preview=hit.chunk_text[:preview_len]
                + ("…" if len(hit.chunk_text) > preview_len else ""),
                search_mode=hit.search_mode,
            )
            for hit in hits
        ],
    )
