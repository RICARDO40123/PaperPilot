"""RAG indexing and Q&A API models (PaperPilot)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PageOffset(BaseModel):
    """1-based page number and character span in merged full_text."""

    page: int = Field(..., ge=1)
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)


class ChunkMetadata(BaseModel):
    """Metadata for a text chunk within a paper."""

    chunk_index: int = 0
    start_char: int = 0
    end_char: int = 0
    word_count: int = 0
    overlap_with_previous: int = 0
    overlap_with_next: int = 0
    section_title: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)


class PaperChunk(BaseModel):
    """A chunk ready for embedding and indexing."""

    chunk_id: str = ""
    paper_id: str
    text: str
    metadata: ChunkMetadata


class IndexSubmitRequest(BaseModel):
    paper_id: str = Field(..., min_length=1, max_length=128)
    text: str = Field(..., min_length=20, max_length=2_000_000)
    title: str | None = Field(default=None, max_length=512)
    page_offsets: list[PageOffset] = Field(default_factory=list)


class IndexStats(BaseModel):
    chunks_created: int = 0
    chunks_indexed: int = 0
    embeddings_generated: int = 0
    errors: int = 0


class IndexJobSubmitResponse(BaseModel):
    job_id: str = Field(..., description="任务 ID，用于轮询索引状态")


class IndexJobStatusResponse(BaseModel):
    job_id: str
    paper_id: str
    status: Literal["queued", "running", "done", "failed"]
    progress: int = Field(default=0, ge=0, le=100)
    error: str | None = None
    stats: IndexStats | None = None
    created_at: datetime


class PaperIndexStatusResponse(BaseModel):
    paper_id: str
    indexed: bool = False
    chunk_count: int = 0
    job_status: Literal["queued", "running", "done", "failed", "none"] = "none"


class RetrievalHit(BaseModel):
    chunk_id: str
    chunk_text: str
    section_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    score: float = 0.0
    search_mode: Literal["hybrid", "bm25"] = "hybrid"
    paper_id: str = ""


class RagSource(BaseModel):
    chunk_id: str = ""
    section_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    excerpt: str = ""


class AskRequest(BaseModel):
    paper_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=20)
    use_hybrid: bool = True


class AskResponse(BaseModel):
    query: str
    answer: str
    sources: list[RagSource] = Field(default_factory=list)
    chunks_used: int = 0
    search_mode: Literal["hybrid", "bm25"] = "hybrid"


class AgenticAskResponse(AskResponse):
    reasoning_steps: list[str] = Field(default_factory=list)
    retrieval_attempts: int = 0


class DebugSearchHit(BaseModel):
    chunk_id: str
    score: float = 0.0
    section_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    text_preview: str = ""
    search_mode: Literal["hybrid", "bm25"] = "hybrid"


class DebugSearchResponse(BaseModel):
    paper_id: str
    query: str
    expanded_query: str = ""
    search_mode: Literal["hybrid", "bm25"] = "hybrid"
    hits: list[DebugSearchHit] = Field(default_factory=list)
