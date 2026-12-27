"""Shared translation prompt + LLM call (sync routes and background jobs)."""

from __future__ import annotations

from models.translate import TranslateRequest
from services import llm

TRANSLATE_SYSTEM = """你是学术英文翻译助手。
任务：将用户提供的英文内容忠实翻译为中文。

规则：
1. 只输出中文翻译结果，不要解释，不要额外补充。
2. 保留原文段落顺序与语义分段；不要改写成摘要。
2.1 若 mode=page：PDF 双栏抽取常含大量空格/错位换行，请按**中文单栏连续正文**输出；不要保留左右栏空白，不要逐行对齐原文栏宽。
3. 术语尽量统一；公式、变量名、引用编号保持原样。
4. 如果输入非英文或混合文本，也尽量按原结构翻译可翻译部分。
"""


def _normalize_page_source(text: str) -> str:
    """Collapse column gaps from two-column PDF extraction before translation."""
    if not text:
        return ""
    lines: list[str] = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if line:
            lines.append(line)
    return "\n\n".join(lines)


def build_translate_user_message(req: TranslateRequest) -> str:
    body = _normalize_page_source(req.text) if req.mode == "page" else req.text.strip()
    return f"mode={req.mode}\n\n原文：\n{body}"


def translate_to_zh(req: TranslateRequest) -> str:
    user_msg = build_translate_user_message(req)
    zh = llm.chat_text(TRANSLATE_SYSTEM, user_msg)
    return zh.strip()
