from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class ReviewRequest(BaseModel):
    papernotes: list[str] | None = Field(
        default=None,
        min_length=2,
        max_length=20,
        description="每篇论文的 PaperNote Markdown（按顺序编号用于引用 [1]..）。",
    )
    # backward-compatible: old field name
    tables: list[str] | None = Field(
        default=None,
        min_length=2,
        max_length=20,
        description="兼容旧字段名（历史表格输入）。",
    )
    paper_ids: list[str] | None = Field(
        default=None,
        max_length=20,
        description="参与 cross-paper RAG 的 paper_id 列表（与 papernotes 顺序对齐）。",
    )
    paper_titles: list[str] | None = Field(
        default=None,
        max_length=20,
        description="论文标题或文件名，用于 RAG 片段标注。",
    )
    use_rag: bool = Field(
        default=False,
        description="是否在 PaperNote 之外注入各篇原文检索片段。",
    )
    rag_query: str | None = Field(
        default=None,
        max_length=2000,
        description="跨篇检索 query；默认使用内置宽检索关键词。",
    )

    @model_validator(mode="after")
    def _validate_rag_fields(self) -> ReviewRequest:
        if self.use_rag and self.paper_ids:
            notes = self.sources()
            if len(self.paper_ids) != len(notes):
                raise ValueError("paper_ids 数量须与 PaperNote 条数一致。")
        return self

    def sources(self) -> list[str]:
        if self.papernotes:
            return self.papernotes
        if self.tables:
            return self.tables
        return []
