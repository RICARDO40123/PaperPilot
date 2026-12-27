"""Extract API response models."""

from pydantic import BaseModel, Field

from models.rag import PageOffset


class ExtractResponse(BaseModel):
    """POST /extract/file 返回：正文与 PDF 质量档位（不经 LLM）。"""

    text: str = Field(..., description="合并后的纯文本")
    pdf_quality: str = Field(..., description="良好 / 降级 / 严重降级 及简短原因")
    source: str = Field(default="upload", description="upload | url")
    warning: str | None = Field(default=None, description="可选提示")
    page_offsets: list[PageOffset] = Field(
        default_factory=list,
        description="各页在 text 中的字符区间（1-based 页码）",
    )


class PageTextResponse(BaseModel):
    """POST /extract/page-text 返回：单页正文。"""

    page: int = Field(..., description="1-based 页码")
    page_count: int = Field(..., description="总页数")
    text: str = Field(default="", description="该页抽取文本")
