"""In-memory job store for async analyze tasks (dev-friendly; not multi-process safe)."""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from models.analysis import AnalyzeRequest, AnalyzeResponse
from models.reading_api import (
    ReadingAdviseRequest,
    RecommendReadingRequest,
    StructureIntentRequest,
)
from models.rag import IndexStats, IndexSubmitRequest
from models.translate import TranslateRequest, TranslateResponse
from services.rag_config import load_rag_config

JOB_TTL_SECONDS = 30 * 60
MAX_CONCURRENT_ANALYZE = 2
MAX_CONCURRENT_TRANSLATE = 2
MAX_CONCURRENT_READING = 2
MAX_CONCURRENT_INDEX = load_rag_config().max_concurrent_index

_log = logging.getLogger("paperpilot.task_store")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _age_seconds(created_at: datetime) -> float:
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    return (_utc_now() - created_at).total_seconds()


@dataclass
class AnalyzeJobRecord:
    job_id: str
    request: AnalyzeRequest
    status: str  # queued | running | done | failed
    progress: int = 0
    result: AnalyzeResponse | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=_utc_now)


class AnalyzeJobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, AnalyzeJobRecord] = {}
        self._concurrency = threading.Semaphore(MAX_CONCURRENT_ANALYZE)

    def acquire_concurrency_slot(self, blocking: bool = True, timeout: float | None = None) -> bool:
        if timeout is None:
            return self._concurrency.acquire(blocking=blocking)
        return self._concurrency.acquire(blocking=blocking, timeout=timeout)

    def release_concurrency_slot(self) -> None:
        self._concurrency.release()

    def _cleanup_unlocked(self) -> None:
        to_del = [
            jid
            for jid, rec in self._jobs.items()
            if _age_seconds(rec.created_at) > JOB_TTL_SECONDS
        ]
        for jid in to_del:
            del self._jobs[jid]

    def cleanup(self) -> None:
        with self._lock:
            self._cleanup_unlocked()

    def submit(self, req: AnalyzeRequest) -> str:
        self.cleanup()
        job_id = str(uuid.uuid4())
        rec = AnalyzeJobRecord(job_id=job_id, request=req, status="queued", progress=0)
        with self._lock:
            self._jobs[job_id] = rec
        _log.info("analyze job submitted job_id=%s", job_id)
        return job_id

    def get(self, job_id: str) -> AnalyzeJobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update_status(
        self,
        job_id: str,
        status: str,
        *,
        progress: int | None = None,
        result: AnalyzeResponse | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return
            rec.status = status
            if progress is not None:
                rec.progress = progress
            if result is not None:
                rec.result = result
            if error is not None:
                rec.error = error


analyze_job_store = AnalyzeJobStore()


def _run_analyze_job(job_id: str) -> None:
    from services.analyze_pipeline import run_analyze

    store = analyze_job_store
    rec = store.get(job_id)
    if not rec:
        _log.warning("analyze job missing record job_id=%s", job_id)
        return

    store.update_status(job_id, "queued", progress=0)
    if not store.acquire_concurrency_slot(blocking=True):
        _log.warning("analyze job no concurrency slot job_id=%s", job_id)
        store.update_status(job_id, "failed", error="无法获取分析并发槽位")
        return
    try:
        _log.info("analyze job running job_id=%s", job_id)
        store.update_status(job_id, "running", progress=10)
        resp = run_analyze(rec.request)
        store.update_status(job_id, "done", progress=100, result=resp)
        _log.info("analyze job done job_id=%s", job_id)
    except Exception as e:  # noqa: BLE001
        _log.warning("analyze job failed job_id=%s: %s", job_id, e)
        store.update_status(job_id, "failed", progress=0, error=str(e))
    finally:
        store.release_concurrency_slot()


def start_analyze_job(job_id: str) -> None:
    t = threading.Thread(target=_run_analyze_job, args=(job_id,), daemon=True)
    t.start()


# --- Translate jobs ---


@dataclass
class TranslateJobRecord:
    job_id: str
    request: TranslateRequest
    status: str
    progress: int = 0
    result: TranslateResponse | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=_utc_now)


class TranslateJobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, TranslateJobRecord] = {}
        self._concurrency = threading.Semaphore(MAX_CONCURRENT_TRANSLATE)

    def acquire_concurrency_slot(self, blocking: bool = True, timeout: float | None = None) -> bool:
        if timeout is None:
            return self._concurrency.acquire(blocking=blocking)
        return self._concurrency.acquire(blocking=blocking, timeout=timeout)

    def release_concurrency_slot(self) -> None:
        self._concurrency.release()

    def _cleanup_unlocked(self) -> None:
        to_del = [
            jid
            for jid, rec in self._jobs.items()
            if _age_seconds(rec.created_at) > JOB_TTL_SECONDS
        ]
        for jid in to_del:
            del self._jobs[jid]

    def cleanup(self) -> None:
        with self._lock:
            self._cleanup_unlocked()

    def submit(self, req: TranslateRequest) -> str:
        self.cleanup()
        job_id = str(uuid.uuid4())
        rec = TranslateJobRecord(job_id=job_id, request=req, status="queued", progress=0)
        with self._lock:
            self._jobs[job_id] = rec
        _log.info("translate job submitted job_id=%s", job_id)
        return job_id

    def get(self, job_id: str) -> TranslateJobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update_status(
        self,
        job_id: str,
        status: str,
        *,
        progress: int | None = None,
        result: TranslateResponse | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return
            rec.status = status
            if progress is not None:
                rec.progress = progress
            if result is not None:
                rec.result = result
            if error is not None:
                rec.error = error


translate_job_store = TranslateJobStore()


def _run_translate_job(job_id: str) -> None:
    from services.translate_core import translate_to_zh

    store = translate_job_store
    rec = store.get(job_id)
    if not rec:
        _log.warning("translate job missing record job_id=%s", job_id)
        return

    store.update_status(job_id, "queued", progress=0)
    if not store.acquire_concurrency_slot(blocking=True):
        _log.warning("translate job no concurrency slot job_id=%s", job_id)
        store.update_status(job_id, "failed", error="无法获取翻译并发槽位")
        return
    try:
        _log.info("translate job running job_id=%s", job_id)
        store.update_status(job_id, "running", progress=10)
        zh = translate_to_zh(rec.request)
        store.update_status(job_id, "done", progress=100, result=TranslateResponse(zh=zh))
        _log.info("translate job done job_id=%s", job_id)
    except Exception as e:  # noqa: BLE001
        _log.warning("translate job failed job_id=%s: %s", job_id, e)
        store.update_status(job_id, "failed", progress=0, error=str(e))
    finally:
        store.release_concurrency_slot()


def start_translate_job(job_id: str) -> None:
    t = threading.Thread(target=_run_translate_job, args=(job_id,), daemon=True)
    t.start()


# --- Reading jobs (精读) ---


@dataclass
class ReadingJobRecord:
    job_id: str
    kind: str  # structure | recommend | advise
    structure_body: StructureIntentRequest | None = None
    recommend_body: RecommendReadingRequest | None = None
    advise_body: ReadingAdviseRequest | None = None
    status: str = "queued"
    progress: int = 0
    result: dict | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=_utc_now)


class ReadingJobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, ReadingJobRecord] = {}
        self._concurrency = threading.Semaphore(MAX_CONCURRENT_READING)

    def acquire_concurrency_slot(self, blocking: bool = True, timeout: float | None = None) -> bool:
        if timeout is None:
            return self._concurrency.acquire(blocking=blocking)
        return self._concurrency.acquire(blocking=blocking, timeout=timeout)

    def release_concurrency_slot(self) -> None:
        self._concurrency.release()

    def _cleanup_unlocked(self) -> None:
        to_del = [
            jid
            for jid, rec in self._jobs.items()
            if _age_seconds(rec.created_at) > JOB_TTL_SECONDS
        ]
        for jid in to_del:
            del self._jobs[jid]

    def cleanup(self) -> None:
        with self._lock:
            self._cleanup_unlocked()

    def submit_structure(self, body: StructureIntentRequest) -> str:
        self.cleanup()
        job_id = str(uuid.uuid4())
        rec = ReadingJobRecord(
            job_id=job_id,
            kind="structure",
            structure_body=body,
            status="queued",
        )
        with self._lock:
            self._jobs[job_id] = rec
        _log.info("reading job submitted kind=structure job_id=%s", job_id)
        return job_id

    def submit_recommend(self, body: RecommendReadingRequest) -> str:
        self.cleanup()
        job_id = str(uuid.uuid4())
        rec = ReadingJobRecord(
            job_id=job_id,
            kind="recommend",
            recommend_body=body,
            status="queued",
        )
        with self._lock:
            self._jobs[job_id] = rec
        _log.info("reading job submitted kind=recommend job_id=%s", job_id)
        return job_id

    def submit_advise(self, body: ReadingAdviseRequest) -> str:
        self.cleanup()
        job_id = str(uuid.uuid4())
        rec = ReadingJobRecord(
            job_id=job_id,
            kind="advise",
            advise_body=body,
            status="queued",
        )
        with self._lock:
            self._jobs[job_id] = rec
        _log.info("reading job submitted kind=advise job_id=%s", job_id)
        return job_id

    def get(self, job_id: str) -> ReadingJobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def update_status(
        self,
        job_id: str,
        status: str,
        *,
        progress: int | None = None,
        result: dict | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return
            rec.status = status
            if progress is not None:
                rec.progress = progress
            if result is not None:
                rec.result = result
            if error is not None:
                rec.error = error


reading_job_store = ReadingJobStore()


def _run_reading_job(job_id: str) -> None:
    from services.reading_pipeline import recommend_deep_read, run_pipeline, structure_user_intent

    store = reading_job_store
    rec = store.get(job_id)
    if not rec:
        _log.warning("reading job missing record job_id=%s", job_id)
        return

    store.update_status(job_id, "queued", progress=0)
    if not store.acquire_concurrency_slot(blocking=True):
        _log.warning("reading job no concurrency slot job_id=%s kind=%s", job_id, rec.kind)
        store.update_status(job_id, "failed", error="无法获取精读任务并发槽位")
        return
    try:
        _log.info("reading job running job_id=%s kind=%s", job_id, rec.kind)
        store.update_status(job_id, "running", progress=10)
        if rec.kind == "structure" and rec.structure_body:
            out = structure_user_intent(rec.structure_body.user_prompt)
            store.update_status(job_id, "done", progress=100, result=out.model_dump())
            _log.info("reading job done job_id=%s kind=%s", job_id, rec.kind)
        elif rec.kind == "recommend" and rec.recommend_body:
            b = rec.recommend_body
            rec_obj, used, context_mode, sources = recommend_deep_read(
                b.structured_intent,
                b.paper_text,
                b.max_paper_chars,
                paper_id=b.paper_id,
            )
            store.update_status(
                job_id,
                "done",
                progress=100,
                result={
                    "recommendation": rec_obj.model_dump(),
                    "paper_chars_used": used,
                    "context_mode": context_mode,
                    "chunks_used": len(sources),
                    "sources": [item.model_dump() for item in sources],
                },
            )
            _log.info("reading job done job_id=%s kind=%s", job_id, rec.kind)
        elif rec.kind == "advise" and rec.advise_body:
            b = rec.advise_body
            pipe = run_pipeline(
                b.user_prompt,
                paper_text=b.paper_text,
                max_paper_chars=b.max_paper_chars,
                paper_id=b.paper_id,
            )
            store.update_status(
                job_id,
                "done",
                progress=100,
                result=pipe.model_dump(),
            )
            _log.info("reading job done job_id=%s kind=%s", job_id, rec.kind)
        else:
            _log.warning("reading job invalid payload job_id=%s kind=%s", job_id, rec.kind)
            store.update_status(job_id, "failed", error="任务载荷无效")
    except Exception as e:  # noqa: BLE001
        _log.warning("reading job failed job_id=%s kind=%s: %s", job_id, rec.kind, e)
        store.update_status(job_id, "failed", progress=0, error=str(e))
    finally:
        store.release_concurrency_slot()


def start_reading_job(job_id: str) -> None:
    t = threading.Thread(target=_run_reading_job, args=(job_id,), daemon=True)
    t.start()


# --- Index jobs (RAG) ---


@dataclass
class IndexJobRecord:
    job_id: str
    request: IndexSubmitRequest
    status: str
    progress: int = 0
    stats: IndexStats | None = None
    error: str | None = None
    created_at: datetime = field(default_factory=_utc_now)


class IndexJobStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, IndexJobRecord] = {}
        self._concurrency = threading.Semaphore(MAX_CONCURRENT_INDEX)

    def acquire_concurrency_slot(self, blocking: bool = True, timeout: float | None = None) -> bool:
        if timeout is None:
            return self._concurrency.acquire(blocking=blocking)
        return self._concurrency.acquire(blocking=blocking, timeout=timeout)

    def release_concurrency_slot(self) -> None:
        self._concurrency.release()

    def _cleanup_unlocked(self) -> None:
        to_del = [
            jid
            for jid, rec in self._jobs.items()
            if _age_seconds(rec.created_at) > JOB_TTL_SECONDS
        ]
        for jid in to_del:
            del self._jobs[jid]

    def cleanup(self) -> None:
        with self._lock:
            self._cleanup_unlocked()

    def submit(self, req: IndexSubmitRequest) -> str:
        self.cleanup()
        job_id = str(uuid.uuid4())
        rec = IndexJobRecord(job_id=job_id, request=req, status="queued", progress=0)
        with self._lock:
            self._jobs[job_id] = rec
        _log.info("index job submitted job_id=%s paper_id=%s", job_id, req.paper_id)
        return job_id

    def get(self, job_id: str) -> IndexJobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def latest_for_paper(self, paper_id: str) -> IndexJobRecord | None:
        with self._lock:
            matches = [rec for rec in self._jobs.values() if rec.request.paper_id == paper_id]
        if not matches:
            return None
        return max(matches, key=lambda rec: rec.created_at)

    def update_status(
        self,
        job_id: str,
        status: str,
        *,
        progress: int | None = None,
        stats: IndexStats | None = None,
        error: str | None = None,
    ) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if not rec:
                return
            rec.status = status
            if progress is not None:
                rec.progress = progress
            if stats is not None:
                rec.stats = stats
            if error is not None:
                rec.error = error


index_job_store = IndexJobStore()


def _run_index_job(job_id: str) -> None:
    store = index_job_store
    rec = store.get(job_id)
    if not rec:
        _log.warning("index job missing record job_id=%s", job_id)
        return

    store.update_status(job_id, "queued", progress=0)
    if not store.acquire_concurrency_slot(blocking=True):
        _log.warning("index job no concurrency slot job_id=%s", job_id)
        store.update_status(job_id, "failed", error="无法获取索引并发槽位")
        return
    try:
        _log.info("index job running job_id=%s paper_id=%s", job_id, rec.request.paper_id)
        store.update_status(job_id, "running", progress=5)
        from services.index_pipeline import run_index

        store.update_status(job_id, "running", progress=10)
        stats = run_index(
            rec.request.paper_id,
            rec.request.text,
            title=rec.request.title or "",
            page_offsets=rec.request.page_offsets or None,
        )
        if stats.errors:
            store.update_status(
                job_id,
                "failed",
                progress=0,
                stats=stats,
                error="索引过程中发生错误",
            )
        else:
            store.update_status(job_id, "done", progress=100, stats=stats)
            _log.info("index job done job_id=%s paper_id=%s", job_id, rec.request.paper_id)
    except Exception as e:  # noqa: BLE001
        _log.warning("index job failed job_id=%s: %s", job_id, e)
        store.update_status(job_id, "failed", progress=0, error=str(e))
    finally:
        store.release_concurrency_slot()


def start_index_job(job_id: str) -> None:
    t = threading.Thread(target=_run_index_job, args=(job_id,), daemon=True)
    t.start()
