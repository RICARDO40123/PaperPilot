"""PaperPilot Streamlit UI — thin client calling FastAPI."""

import os
import time
import json
import logging
import uuid
import re
import random
from html import escape

import httpx
import streamlit as st
from dotenv import load_dotenv

from services.analyze_pipeline import PAPERNOTE_TEMPLATE, TABLE_TEMPLATE
from services.rag_config import load_rag_config

load_dotenv()

from services.log_config import ensure_paperpilot_logging

ensure_paperpilot_logging(service="streamlit")
_log_ui = logging.getLogger("paperpilot.streamlit")

DEFAULT_BACKEND = "http://127.0.0.1:8000"
TIMEOUT_HEALTH = 10.0
TIMEOUT_EXTRACT = 120.0
TIMEOUT_READING = 180.0
TIMEOUT_ANALYZE = 240.0
TIMEOUT_ANALYZE_JOB = 15.0
TIMEOUT_READING_JOB = 15.0
TIMEOUT_INDEX_JOB = 15.0
TIMEOUT_ASK = 240.0
ANALYZE_POLL_INTERVAL = 1.0
MAX_ANALYZE_JOB_WAIT_SEC = 600.0
MAX_TRANSLATE_JOB_WAIT_SEC = 600.0
MAX_READING_JOB_WAIT_SEC = 600.0
MAX_INDEX_JOB_WAIT_SEC = 600.0
PREVIEW_CHARS = 8000
WAITING_VOCAB_DEFAULT_COUNT = 6
WAITING_VOCAB_TOPN = 120
WAITING_VOCAB_MIN_COUNT = 40
IELTS_WORD_XLS_PATH = os.path.join("IELTSword", "ielts", "ielts.xls")

st.set_page_config(page_title="PaperPilot", layout="wide")
st.title("PaperPilot")

backend_url = os.getenv("BACKEND_URL", DEFAULT_BACKEND).rstrip("/")

if "paper_text" not in st.session_state:
    st.session_state.paper_text = ""
if "reading_structured_intent" not in st.session_state:
    st.session_state.reading_structured_intent = None
if "reading_last_recommendation" not in st.session_state:
    st.session_state.reading_last_recommendation = None
if "analyze_result" not in st.session_state:
    st.session_state.analyze_result = None
if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = b""
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""
if "reader_page_count" not in st.session_state:
    st.session_state.reader_page_count = 0
if "reader_current_page" not in st.session_state:
    st.session_state.reader_current_page = 1
if "reader_page_input" not in st.session_state:
    st.session_state.reader_page_input = 1
if "reader_nav_to_page" not in st.session_state:
    st.session_state.reader_nav_to_page = None
if "reader_page_text_cache" not in st.session_state:
    st.session_state.reader_page_text_cache = {}
if "reader_translation_cache" not in st.session_state:
    st.session_state.reader_translation_cache = {}
if "reader_page_image_cache" not in st.session_state:
    st.session_state.reader_page_image_cache = {}
if "analyze_job_id" not in st.session_state:
    st.session_state.analyze_job_id = None
if "analyze_job_started_at" not in st.session_state:
    st.session_state.analyze_job_started_at = 0.0
if "reader_translate_job_id" not in st.session_state:
    st.session_state.reader_translate_job_id = None
if "reader_translate_job_started_at" not in st.session_state:
    st.session_state.reader_translate_job_started_at = 0.0
if "reader_translate_cache_key" not in st.session_state:
    st.session_state.reader_translate_cache_key = ""
if "reading_job_id" not in st.session_state:
    st.session_state.reading_job_id = None
if "reading_job_started_at" not in st.session_state:
    st.session_state.reading_job_started_at = 0.0
if "reading_job_paper_id" not in st.session_state:
    st.session_state.reading_job_paper_id = None
if "reading_job_kind" not in st.session_state:
    st.session_state.reading_job_kind = ""
if "reader_poll_translate_ui" not in st.session_state:
    st.session_state.reader_poll_translate_ui = {}
if "analyze_poll_ui" not in st.session_state:
    st.session_state.analyze_poll_ui = {}
if "reading_poll_ui" not in st.session_state:
    st.session_state.reading_poll_ui = {}
if "index_job_id" not in st.session_state:
    st.session_state.index_job_id = None
if "index_job_started_at" not in st.session_state:
    st.session_state.index_job_started_at = 0.0
if "index_job_paper_id" not in st.session_state:
    st.session_state.index_job_paper_id = None
if "index_poll_ui" not in st.session_state:
    st.session_state.index_poll_ui = {}

if "papers" not in st.session_state:
    # paper_id -> per-paper isolated state
    st.session_state.papers = {}
if "current_paper_id" not in st.session_state:
    st.session_state.current_paper_id = None
if "analyze_table_markdown" not in st.session_state:
    st.session_state.analyze_table_markdown = ""
if "review_markdown" not in st.session_state:
    st.session_state.review_markdown = ""
if "papernote_markdown" not in st.session_state:
    st.session_state.papernote_markdown = ""
if "papernote_just_generated" not in st.session_state:
    st.session_state.papernote_just_generated = False
if "waiting_vocab_cards" not in st.session_state:
    st.session_state.waiting_vocab_cards = []
if "waiting_vocab_offset" not in st.session_state:
    st.session_state.waiting_vocab_offset = 0
if "waiting_vocab_show_count" not in st.session_state:
    st.session_state.waiting_vocab_show_count = WAITING_VOCAB_DEFAULT_COUNT


def _new_paper_entry(
    paper_id: str,
    pdf_name: str,
    pdf_bytes: bytes,
    paper_text: str = "",
) -> dict:
    inferred_len = len((paper_text or "").strip())
    analyze_default = min(100000, max(2000, inferred_len if inferred_len else 14000))
    reading_default = min(100000, max(2000, inferred_len if inferred_len else 12000))
    return {
        "paper_id": paper_id,
        "pdf_name": pdf_name,
        "pdf_bytes": pdf_bytes,
        "paper_text": paper_text,
        # reader view state
        "reader_page_count": 0,
        "reader_current_page": 1,
        "reader_page_input": 1,
        "reader_nav_to_page": None,
        # reader caches
        "reader_page_text_cache": {},
        "reader_translation_cache": {},
        "reader_page_image_cache": {},
        # analyze/recommend results
        "analyze_table_markdown": "",
        "papernote_markdown": "",
        "reading_structured_intent": None,
        "reading_last_recommendation": None,
        "analyze_max_chars": analyze_default,
        "reading_max_paper_chars": reading_default,
        "waiting_vocab_cards": [],
        "waiting_vocab_offset": 0,
        "index_job_id": None,
        "index_ready": False,
        "index_chunk_count": 0,
        "index_error": "",
        "page_offsets": [],
        "rag_last_answer": "",
        "rag_last_sources": [],
        "rag_last_search_mode": "",
    }


def _ensure_current_paper_id() -> str | None:
    pid = st.session_state.current_paper_id
    if pid and pid in st.session_state.papers:
        return pid
    if st.session_state.papers:
        st.session_state.current_paper_id = next(iter(st.session_state.papers.keys()))
        return st.session_state.current_paper_id
    return None


def _bind_current_paper_to_session_state() -> None:
    pid = _ensure_current_paper_id()
    if not pid:
        return
    paper = st.session_state.papers[pid]

    st.session_state.pdf_bytes = paper["pdf_bytes"]
    st.session_state.pdf_name = paper["pdf_name"]

    st.session_state.paper_text = paper.get("paper_text", "")

    st.session_state.reader_page_count = int(paper.get("reader_page_count", 0) or 0)
    st.session_state.reader_current_page = int(
        paper.get("reader_current_page", 1) or 1
    )
    st.session_state.reader_page_input = int(paper.get("reader_page_input", 1) or 1)
    st.session_state.reader_nav_to_page = paper.get("reader_nav_to_page")

    st.session_state.reader_page_text_cache = paper["reader_page_text_cache"]
    st.session_state.reader_translation_cache = paper["reader_translation_cache"]
    st.session_state.reader_page_image_cache = paper["reader_page_image_cache"]

    st.session_state.analyze_table_markdown = paper.get("analyze_table_markdown", "")
    st.session_state.papernote_markdown = paper.get("papernote_markdown", "")
    st.session_state.analyze_max_chars = int(
        paper.get("analyze_max_chars", st.session_state.get("analyze_max_chars", 14000))
    )
    st.session_state.reading_max_paper_chars = int(
        paper.get(
            "reading_max_paper_chars",
            st.session_state.get("reading_max_paper_chars", 12000),
        )
    )

    st.session_state.reading_structured_intent = paper.get(
        "reading_structured_intent"
    )
    st.session_state.reading_last_recommendation = paper.get(
        "reading_last_recommendation"
    )
    st.session_state.waiting_vocab_cards = list(paper.get("waiting_vocab_cards", []))
    st.session_state.waiting_vocab_offset = int(paper.get("waiting_vocab_offset", 0) or 0)
    if paper.get("index_job_id") and not paper.get("index_ready"):
        st.session_state.index_job_id = paper.get("index_job_id")
        st.session_state.index_job_paper_id = pid
        if not st.session_state.get("index_job_started_at"):
            st.session_state.index_job_started_at = time.time()
    st.session_state.rag_last_answer = str(paper.get("rag_last_answer", "") or "")
    st.session_state.rag_last_sources = list(paper.get("rag_last_sources", []) or [])
    st.session_state.rag_last_search_mode = str(paper.get("rag_last_search_mode", "") or "")


def _persist_current_paper_from_session_state() -> None:
    pid = _ensure_current_paper_id()
    if not pid:
        return
    paper = st.session_state.papers[pid]

    paper["pdf_bytes"] = st.session_state.pdf_bytes
    paper["pdf_name"] = st.session_state.pdf_name
    paper["paper_text"] = st.session_state.paper_text

    paper["reader_page_count"] = st.session_state.reader_page_count
    paper["reader_current_page"] = st.session_state.reader_current_page
    paper["reader_page_input"] = st.session_state.reader_page_input
    paper["reader_nav_to_page"] = st.session_state.reader_nav_to_page

    paper["reader_page_text_cache"] = st.session_state.reader_page_text_cache
    paper["reader_translation_cache"] = st.session_state.reader_translation_cache
    paper["reader_page_image_cache"] = st.session_state.reader_page_image_cache

    current_table_md = str(st.session_state.get("analyze_table_markdown", "") or "")
    cached_table_md = str(paper.get("analyze_table_markdown", "") or "")
    if current_table_md.strip():
        paper["analyze_table_markdown"] = current_table_md
    elif cached_table_md:
        # Prevent blank overwrite when switching modules/reruns.
        st.session_state.analyze_table_markdown = cached_table_md
    else:
        paper["analyze_table_markdown"] = ""

    current_note_md = str(st.session_state.get("papernote_markdown", "") or "")
    cached_note_md = str(paper.get("papernote_markdown", "") or "")
    if current_note_md.strip():
        paper["papernote_markdown"] = current_note_md
    elif cached_note_md:
        # Prevent blank overwrite when switching modules/reruns.
        st.session_state.papernote_markdown = cached_note_md
    else:
        paper["papernote_markdown"] = ""
    paper["analyze_max_chars"] = int(
        st.session_state.get("analyze_max_chars", paper.get("analyze_max_chars", 14000))
    )
    paper["reading_max_paper_chars"] = int(
        st.session_state.get(
            "reading_max_paper_chars",
            paper.get("reading_max_paper_chars", 12000),
        )
    )

    paper["reading_structured_intent"] = st.session_state.reading_structured_intent
    paper["reading_last_recommendation"] = st.session_state.reading_last_recommendation
    paper["waiting_vocab_cards"] = list(st.session_state.get("waiting_vocab_cards", []))
    paper["waiting_vocab_offset"] = int(st.session_state.get("waiting_vocab_offset", 0) or 0)
    if st.session_state.get("index_job_id") and st.session_state.get("index_job_paper_id") == pid:
        paper["index_job_id"] = st.session_state.index_job_id
        paper["index_ready"] = bool(paper.get("index_ready", False))
        paper["index_chunk_count"] = int(paper.get("index_chunk_count", 0) or 0)
    paper["rag_last_answer"] = str(st.session_state.get("rag_last_answer", "") or "")
    paper["rag_last_sources"] = list(st.session_state.get("rag_last_sources", []) or [])
    paper["rag_last_search_mode"] = str(st.session_state.get("rag_last_search_mode", "") or "")


def _current_paper_filename_prefix() -> str:
    name = str(st.session_state.get("pdf_name", "") or "").strip()
    if not name:
        return "paper"
    stem = os.path.splitext(name)[0].strip()
    stem = stem.replace(" ", "_")
    return stem or "paper"


def _current_paper_id() -> str:
    return str(st.session_state.get("current_paper_id") or "")


def _index_submit_payload(paper_id: str, text: str, title: str) -> dict:
    paper = st.session_state.papers.get(paper_id, {})
    return {
        "paper_id": paper_id,
        "text": text,
        "title": title,
        "page_offsets": list(paper.get("page_offsets") or []),
    }


def _safe_name_stem(name: str) -> str:
    stem = os.path.splitext(str(name).strip())[0]
    stem = stem.replace(" ", "_")
    return stem or "paper"


def _looks_like_word(cell: str) -> bool:
    s = str(cell or "").strip()
    if not s:
        return False
    # accept single words and multi-word phrases
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z' -]{0,80}", s))


def _normalize_word(word: str) -> str:
    w = re.sub(r"\s+", " ", str(word or "").strip().lower())
    return re.sub(r"[^a-z' -]", "", w)


def _load_ielts_vocab() -> dict[str, dict]:
    try:
        xlrd = __import__("xlrd")
    except Exception:
        return {}
    path = os.path.join(os.getcwd(), IELTS_WORD_XLS_PATH)
    if not os.path.exists(path):
        return {}
    try:
        wb = xlrd.open_workbook(path)
    except Exception:
        # Some legacy xls files need GBK override.
        wb = xlrd.open_workbook(path, encoding_override="cp936")
    if wb.nsheets <= 0:
        return {}
    sh = wb.sheet_by_index(0)
    if sh.nrows <= 0 or sh.ncols <= 0:
        return {}

    english_cols: list[int] = []
    sample_rows = min(sh.nrows, 150)
    for c in range(sh.ncols):
        hits = 0
        total = 0
        for r in range(sample_rows):
            v = str(sh.cell_value(r, c)).strip()
            if not v:
                continue
            total += 1
            if _looks_like_word(v):
                hits += 1
        if total >= 8 and hits / max(total, 1) >= 0.55:
            english_cols.append(c)

    vocab: dict[str, dict] = {}
    for c in english_cols:
        m_col = c + 1
        if m_col >= sh.ncols:
            continue
        for r in range(sh.nrows):
            raw_word = str(sh.cell_value(r, c)).strip()
            if not _looks_like_word(raw_word):
                continue
            word = _normalize_word(raw_word)
            if not word:
                continue
            meaning = str(sh.cell_value(r, m_col)).strip()
            meaning_text = meaning if meaning else "—"
            collocation = raw_word.strip() if " " in raw_word.strip() else "—"
            vocab[word] = {
                "word": raw_word.strip(),
                "meaning": meaning_text,
                "collocation": collocation,
            }
    return vocab


@st.cache_data(show_spinner=False)
def _cached_ielts_vocab() -> dict[str, dict]:
    return _load_ielts_vocab()


def _simple_lemma(token: str) -> str:
    w = token.lower()
    if len(w) > 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 3 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("es"):
        return w[:-2]
    if len(w) > 2 and w.endswith("s"):
        return w[:-1]
    return w


def _paper_vocab_cards(paper_text: str, top_n: int = WAITING_VOCAB_TOPN) -> list[dict]:
    vocab = _cached_ielts_vocab()
    if not vocab:
        return []
    words = re.findall(r"[A-Za-z][A-Za-z' -]{0,40}", paper_text or "")
    counts: dict[str, int] = {}
    examples: dict[str, str] = {}
    sentences = re.split(r"(?<=[.!?])\s+", str(paper_text or ""))

    for token in words:
        base = _simple_lemma(_normalize_word(token))
        if not base:
            continue
        if base in vocab:
            counts[base] = counts.get(base, 0) + 1

    for sentence in sentences:
        s = sentence.strip()
        if len(s) < 20:
            continue
        norm = _normalize_word(s)
        for w in counts:
            if w in examples:
                continue
            if re.search(rf"\b{re.escape(w)}\b", norm):
                examples[w] = s[:180]

    ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:top_n]
    cards: list[dict] = []
    for w, freq in ranked:
        meta = vocab[w]
        cards.append(
            {
                "word": meta.get("word", w),
                "freq": int(freq),
                "meaning": meta.get("meaning", "—"),
                "collocation": meta.get("collocation", "—"),
                "example": examples.get(w, "暂无论文例句"),
            }
        )

    # If matched words are fewer than target, randomly sample from IELTS vocab
    # to make the waiting-learning pool more stable.
    if len(cards) < WAITING_VOCAB_MIN_COUNT:
        existed = {str(c.get("word", "")).strip().lower() for c in cards}
        pool = [k for k, v in vocab.items() if str(v.get("word", k)).strip().lower() not in existed]
        need = WAITING_VOCAB_MIN_COUNT - len(cards)
        if pool and need > 0:
            sampled = random.sample(pool, k=min(need, len(pool)))
            for w in sampled:
                meta = vocab[w]
                cards.append(
                    {
                        "word": meta.get("word", w),
                        "freq": 0,
                        "meaning": meta.get("meaning", "—"),
                        "collocation": meta.get("collocation", "—"),
                        "example": "暂无论文例句",
                    }
                )
    return cards


def _fmt_recommendation(data: dict) -> str:
    rec = data.get("recommendation", data)
    lines = [
        f"### 结论：{'**建议精读**' if rec.get('should_deep_read') else '**可先略读或不精读**'}",
        f"**一句话**：{rec.get('summary_verdict', '')}",
        "",
        "**支持精读**",
    ]
    for x in rec.get("reasons_pro") or []:
        lines.append(f"- {x}")
    lines.extend(["", "**需谨慎 / 不精读**"])
    for x in rec.get("reasons_con") or []:
        lines.append(f"- {x}")
    lines.extend(["", "**下一步**"])
    for x in rec.get("next_steps") or []:
        lines.append(f"- {x}")
    return "\n".join(lines)


def _recommendation_to_markdown(data: dict) -> str:
    rec = data.get("recommendation", data)
    used = int(data.get("paper_chars_used", 0) or 0)
    lines = [
        "# 精读建议",
        "",
        f"- 论文摘录使用字符数：{used}",
        "",
        _fmt_recommendation({"recommendation": rec}),
        "",
    ]
    return "\n".join(lines)


def _pdf_file_tuple() -> tuple[str, bytes, str]:
    return (
        st.session_state.pdf_name or "uploaded.pdf",
        st.session_state.pdf_bytes,
        "application/pdf",
    )


def _fetch_page_text(page: int) -> tuple[str, int]:
    key = f"page_text::{page}"
    cached = st.session_state.reader_page_text_cache.get(key)
    if isinstance(cached, tuple) and len(cached) == 2:
        return cached
    files = {"file": _pdf_file_tuple()}
    data = {"page": str(page)}
    with httpx.Client(timeout=TIMEOUT_EXTRACT, trust_env=False) as client:
        r = client.post(f"{backend_url}/extract/page-text", files=files, data=data)
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:  # noqa: BLE001
            detail = r.text
        raise RuntimeError(f"获取第 {page} 页文本失败（HTTP {r.status_code}）：{detail}")
    body = r.json()
    text = str(body.get("text", ""))
    page_count = int(body.get("page_count", 0))
    st.session_state.reader_page_text_cache[key] = (text, page_count)
    return text, page_count


def _fetch_page_image(page: int, dpi: int) -> bytes:
    cache_key = f"page_image::{page}::{dpi}"
    cache = st.session_state.reader_page_image_cache
    if isinstance(cache, dict):
        hit = cache.get(cache_key)
        if isinstance(hit, (bytes, bytearray)):
            return bytes(hit)
    files = {"file": _pdf_file_tuple()}
    data = {"page": str(page), "dpi": str(dpi)}
    with httpx.Client(timeout=TIMEOUT_EXTRACT, trust_env=False) as client:
        r = client.post(f"{backend_url}/extract/page-image", files=files, data=data)
    if r.status_code != 200:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:  # noqa: BLE001
            detail = r.text
        raise RuntimeError(f"渲染第 {page} 页图片失败（HTTP {r.status_code}）：{detail}")
    out = r.content
    if isinstance(cache, dict):
        cache[cache_key] = out
    return out


def _normalize_translation_display(text: str) -> str:
    """Single-column display: drop column-padding spaces from PDF/LLM output."""
    if not text:
        return "—"
    lines: list[str] = []
    for raw in text.splitlines():
        line = " ".join(raw.split())
        if line:
            lines.append(line)
    return "\n\n".join(lines) if lines else "—"


def _render_page_like(text: str, height: int = 780) -> None:
    safe = escape(_normalize_translation_display(text))
    st.markdown(
        f"""
<div style="
    background: white;
    border: 1px solid #ddd;
    border-radius: 8px;
    padding: 22px 26px;
    min-height: {height}px;
    max-height: {height}px;
    overflow: auto;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
">
  <div style="
      white-space: pre-line;
      line-height: 1.8;
      font-size: 16px;
      color: #222;
      font-family: 'Times New Roman', 'Noto Serif SC', serif;
  ">{safe}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


class _ApiKeyConfigAbort(RuntimeError):
    """Raised when LLM is unavailable due to missing API key (message already shown)."""


def _http_detail(resp: httpx.Response) -> str:
    try:
        return str(resp.json().get("detail", resp.text))
    except Exception:  # noqa: BLE001
        return resp.text


def _is_api_key_error(status: int | None, detail: str) -> bool:
    d = detail or ""
    if status == 503 and "OPENAI_API_KEY" in d:
        return True
    return "未配置环境变量 OPENAI_API_KEY" in d


def _show_api_key_setup_hint(component: str) -> None:
    st.error(f"**[{component}] 缺少 API Key 配置**")
    st.markdown(
        "翻译、全文分析、精读建议、论文问答等功能需要大模型。"
        "请在项目根目录完成以下步骤：\n"
        "1. `copy .env.example .env`（Linux/macOS：`cp .env.example .env`）\n"
        "2. 在 `.env` 中填写 `OPENAI_API_KEY=你的密钥`（默认兼容阿里云百炼）\n"
        "3. **重启后端**：`uvicorn api.main:app --reload --port 8000`\n\n"
        "作者不会提供 API Key，请自行申请。"
    )


def _api_err(component: str, status: int, detail: str) -> None:
    if _is_api_key_error(status, detail):
        _show_api_key_setup_hint(component)
    else:
        st.error(f"[{component}] HTTP {status}：{detail}")


def _detail_err(component: str, detail: str, status: int | None = None) -> None:
    if _is_api_key_error(status, detail):
        _show_api_key_setup_hint(component)
    else:
        st.error(f"[{component}] {detail}")


def _fetch_llm_configured(backend: str) -> bool | None:
    """Return True/False for llm_configured, or None if backend unreachable."""
    try:
        with httpx.Client(timeout=TIMEOUT_HEALTH, trust_env=False) as client:
            r = client.get(f"{backend.rstrip('/')}/health")
        if r.status_code != 200:
            return None
        return bool(r.json().get("llm_configured", True))
    except httpx.RequestError:
        return None


def _render_llm_config_banner(backend: str) -> None:
    configured = _fetch_llm_configured(backend)
    if configured is False:
        st.warning(
            "⚠️ **大模型功能未就绪**：后端未检测到 `OPENAI_API_KEY`。\n\n"
            "这不是程序坏了，是你本地还没配置 API Key。"
            "PDF 抽取与阅读原文仍可用；翻译、分析、精读、问答需要 Key。\n\n"
            "请复制 `.env.example` → `.env`，填入**你自己的** Key，"
            "然后**重启 uvicorn 后端**（只改 `.env` 不重启不会生效）。"
        )


def _render_page_like_html(text: str, height: int = 780) -> str:
    safe = escape(_normalize_translation_display(text))
    return f"""
<div style="
    background: white;
    border: 1px solid #ddd;
    border-radius: 8px;
    padding: 22px 26px;
    min-height: {height}px;
    max-height: {height}px;
    overflow: auto;
    box-shadow: 0 1px 3px rgba(0,0,0,0.08);
">
  <div style="
      white-space: pre-line;
      line-height: 1.8;
      font-size: 16px;
      color: #222;
      font-family: 'Times New Roman', 'Noto Serif SC', serif;
  ">{safe}</div>
</div>
"""


def _iter_ndjson_events(resp: httpx.Response):
    for line in resp.iter_lines():
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def _sync_paper_index_from_backend(paper_id: str) -> None:
    """若磁盘索引已就绪但会话未同步，从后端拉取状态。"""
    if not paper_id or paper_id not in st.session_state.papers:
        return
    paper = st.session_state.papers[paper_id]
    if paper.get("index_ready"):
        return
    try:
        with httpx.Client(timeout=TIMEOUT_INDEX_JOB, trust_env=False) as client:
            r = client.get(f"{backend_url}/index/status/{paper_id}")
        if r.status_code != 200:
            return
        body = r.json()
        if not body.get("indexed"):
            return
        chunk_count = int(body.get("chunk_count") or 0)
        paper["index_ready"] = chunk_count > 0
        paper["index_chunk_count"] = chunk_count
        paper["index_job_id"] = None
        paper["index_error"] = ""
        if st.session_state.get("index_job_paper_id") == paper_id:
            st.session_state.index_job_id = None
            st.session_state.index_job_paper_id = None
            st.session_state.index_poll_ui = {}
    except httpx.RequestError as e:
        _log_ui.warning("同步索引状态失败 paper_id=%s: %s", paper_id, e)


def _sync_papers_index_from_backend(paper_ids: list[str]) -> None:
    """批量从后端同步索引状态（综合综述等跨篇场景）。"""
    seen: set[str] = set()
    for pid in paper_ids:
        if pid and pid not in seen:
            seen.add(pid)
            _sync_paper_index_from_backend(pid)


def _has_background_jobs() -> bool:
    return bool(
        st.session_state.reader_translate_job_id
        or st.session_state.analyze_job_id
        or st.session_state.reading_job_id
        or st.session_state.index_job_id
    )


def _poll_background_jobs_once() -> bool:
    """轮询后台任务一次；返回 True 表示有任务刚完成，需要整页 rerun。"""
    completed = False

    def _index() -> None:
        nonlocal completed
        iid = st.session_state.index_job_id
        if not iid:
            st.session_state.index_poll_ui = {}
            return
        elapsed_i = time.time() - float(st.session_state.index_job_started_at or 0)
        if elapsed_i > MAX_INDEX_JOB_WAIT_SEC:
            st.session_state.index_job_id = None
            st.session_state.index_job_paper_id = None
            st.session_state.index_poll_ui = {}
            st.error("索引任务等待超时，请重试。")
            return
        try:
            with httpx.Client(timeout=TIMEOUT_INDEX_JOB, trust_env=False) as client_s:
                r = client_s.get(f"{backend_url}/index/job/{iid}")
            if r.status_code == 404:
                if target_pid and target_pid in st.session_state.papers:
                    st.session_state.papers[target_pid]["index_job_id"] = None
                    st.session_state.papers[target_pid]["index_error"] = (
                        "索引任务已过期（后端可能已重启）。请点击「重新提交索引」。"
                    )
                st.session_state.index_job_id = None
                st.session_state.index_job_paper_id = None
                st.session_state.index_poll_ui = {}
                st.warning("索引任务已过期或不存在。")
                return
            if r.status_code != 200:
                try:
                    detail = r.json().get("detail", r.text)
                except Exception:  # noqa: BLE001
                    detail = r.text
                st.error(f"查询索引任务失败（HTTP {r.status_code}）：{detail}")
                return
            job = r.json()
            status = job.get("status", "")
            prog = int(job.get("progress") or 0)
            target_pid = st.session_state.index_job_paper_id
            if status in ("queued", "running"):
                st.session_state.index_poll_ui = {
                    "progress": prog,
                    "msg": (
                        "论文索引：排队中…"
                        if status == "queued"
                        else "论文索引：分块与向量化中…"
                    ),
                }
            elif status == "failed":
                err = job.get("error") or "索引失败"
                st.error(err)
                if target_pid and target_pid in st.session_state.papers:
                    st.session_state.papers[target_pid]["index_ready"] = False
                    st.session_state.papers[target_pid]["index_job_id"] = None
                    st.session_state.papers[target_pid]["index_error"] = err
                st.session_state.index_job_id = None
                st.session_state.index_job_paper_id = None
                st.session_state.index_poll_ui = {}
            elif status == "done":
                stats = job.get("stats") or {}
                chunk_count = int(stats.get("chunks_indexed") or stats.get("chunks_created") or 0)
                if target_pid and target_pid in st.session_state.papers:
                    paper = st.session_state.papers[target_pid]
                    paper["index_ready"] = chunk_count > 0
                    paper["index_chunk_count"] = chunk_count
                    paper["index_job_id"] = None
                    paper["index_error"] = ""
                st.session_state.index_job_id = None
                st.session_state.index_job_paper_id = None
                st.session_state.index_poll_ui = {}
                completed = True
            else:
                st.session_state.index_poll_ui = {}
                st.warning(f"未知索引任务状态：{status}")
        except httpx.RequestError as e:
            _log_ui.warning("索引轮询请求失败: %s", e)
            st.error(f"索引轮询失败：{e}")

    def _reading() -> None:
        nonlocal completed
        rid = st.session_state.reading_job_id
        if not rid:
            st.session_state.reading_poll_ui = {}
            return
        elapsed_r = time.time() - float(st.session_state.reading_job_started_at or 0)
        if elapsed_r > MAX_READING_JOB_WAIT_SEC:
            st.session_state.reading_job_id = None
            st.session_state.reading_job_paper_id = None
            st.session_state.reading_poll_ui = {}
            st.error("精读任务等待超时，请重试。")
            return
        try:
            with httpx.Client(timeout=TIMEOUT_READING_JOB, trust_env=False) as client_s:
                r = client_s.get(f"{backend_url}/reading/job/{rid}")
            if r.status_code == 404:
                st.session_state.reading_job_id = None
                st.session_state.reading_job_paper_id = None
                st.session_state.reading_poll_ui = {}
                st.warning("精读任务已过期或不存在。")
                return
            if r.status_code != 200:
                try:
                    detail = r.json().get("detail", r.text)
                except Exception:  # noqa: BLE001
                    detail = r.text
                st.error(f"查询精读任务失败（HTTP {r.status_code}）：{detail}")
                return
            job = r.json()
            status = job.get("status", "")
            kind = job.get("kind", st.session_state.reading_job_kind)
            prog = int(job.get("progress") or 0)
            if status in ("queued", "running"):
                st.session_state.reading_poll_ui = {
                    "progress": prog,
                    "msg": (
                        f"精读（{kind}）：排队中…"
                        if status == "queued"
                        else f"精读（{kind}）：进行中…"
                    ),
                }
            elif status == "failed":
                _detail_err("精读任务", job.get("error") or "任务失败")
                st.session_state.reading_job_id = None
                st.session_state.reading_job_paper_id = None
                st.session_state.reading_poll_ui = {}
            elif status == "done":
                with httpx.Client(timeout=TIMEOUT_READING, trust_env=False) as client_l:
                    rr = client_l.get(f"{backend_url}/reading/result/{rid}")
                if rr.status_code == 200:
                    body = rr.json()
                    st.session_state.reading_job_id = None
                    target_pid = st.session_state.reading_job_paper_id
                    st.session_state.reading_poll_ui = {}
                    if kind == "structure":
                        if target_pid and target_pid in st.session_state.papers:
                            st.session_state.papers[target_pid]["reading_structured_intent"] = body
                            st.session_state.papers[target_pid]["reading_last_recommendation"] = None
                            if target_pid == st.session_state.current_paper_id:
                                st.session_state.reading_structured_intent = body
                                st.session_state.reading_last_recommendation = None
                        else:
                            st.session_state.reading_structured_intent = body
                            st.session_state.reading_last_recommendation = None
                    elif kind == "recommend":
                        if target_pid and target_pid in st.session_state.papers:
                            st.session_state.papers[target_pid]["reading_last_recommendation"] = body
                            if target_pid == st.session_state.current_paper_id:
                                st.session_state.reading_last_recommendation = body
                        else:
                            st.session_state.reading_last_recommendation = body
                    elif kind == "advise":
                        if target_pid and target_pid in st.session_state.papers:
                            st.session_state.papers[target_pid]["reading_structured_intent"] = body.get(
                                "structured_intent"
                            )
                            st.session_state.papers[target_pid]["reading_last_recommendation"] = {
                                "recommendation": body.get("recommendation"),
                                "paper_chars_used": body.get("paper_chars_used", 0),
                            }
                            if target_pid == st.session_state.current_paper_id:
                                st.session_state.reading_structured_intent = body.get(
                                    "structured_intent"
                                )
                                st.session_state.reading_last_recommendation = {
                                    "recommendation": body.get("recommendation"),
                                    "paper_chars_used": body.get("paper_chars_used", 0),
                                }
                        else:
                            st.session_state.reading_structured_intent = body.get(
                                "structured_intent"
                            )
                            st.session_state.reading_last_recommendation = {
                                "recommendation": body.get("recommendation"),
                                "paper_chars_used": body.get("paper_chars_used", 0),
                            }
                    st.session_state.reading_job_paper_id = None
                    completed = True
                else:
                    try:
                        detail = rr.json().get("detail", rr.text)
                    except Exception:  # noqa: BLE001
                        detail = rr.text
                    st.error(f"获取精读结果失败（HTTP {rr.status_code}）：{detail}")
                    st.session_state.reading_job_id = None
                    st.session_state.reading_job_paper_id = None
                    st.session_state.reading_poll_ui = {}
            else:
                st.session_state.reading_poll_ui = {}
                st.warning(f"未知精读任务状态：{status}")
        except httpx.RequestError as e:
            _log_ui.warning("精读轮询请求失败: %s", e)
            st.error(f"精读轮询失败：{e}")

    def _analyze() -> None:
        nonlocal completed
        jid = st.session_state.analyze_job_id
        if not jid:
            st.session_state.analyze_poll_ui = {}
            return
        elapsed = time.time() - float(st.session_state.analyze_job_started_at or 0)
        if elapsed > MAX_ANALYZE_JOB_WAIT_SEC:
            st.session_state.analyze_job_id = None
            st.session_state.analyze_poll_ui = {}
            st.error("分析等待超时，请重试或检查后端与模型服务。")
            return
        try:
            with httpx.Client(timeout=TIMEOUT_ANALYZE_JOB, trust_env=False) as client_s:
                r = client_s.get(f"{backend_url}/analyze/job/{jid}")
            if r.status_code == 404:
                st.session_state.analyze_job_id = None
                st.session_state.analyze_poll_ui = {}
                st.warning("分析任务已过期或不存在，请重新提交。")
                return
            if r.status_code != 200:
                try:
                    detail = r.json().get("detail", r.text)
                except Exception:  # noqa: BLE001
                    detail = r.text
                st.error(f"查询分析任务失败（HTTP {r.status_code}）：{detail}")
                return
            job = r.json()
            status = job.get("status", "")
            prog = int(job.get("progress") or 0)
            if status in ("queued", "running"):
                st.session_state.analyze_poll_ui = {
                    "progress": prog,
                    "msg": (
                        "全文分析：排队中（等待并发槽位）…"
                        if status == "queued"
                        else "全文分析：模型生成中…"
                    ),
                }
            elif status == "failed":
                _detail_err("分析任务", job.get("error") or "分析失败")
                st.session_state.analyze_job_id = None
                st.session_state.analyze_poll_ui = {}
            elif status == "done":
                with httpx.Client(timeout=TIMEOUT_ANALYZE, trust_env=False) as client_l:
                    rr = client_l.get(f"{backend_url}/analyze/result/{jid}")
                if rr.status_code == 200:
                    st.session_state.analyze_result = rr.json()
                    st.session_state.analyze_job_id = None
                    st.session_state.analyze_poll_ui = {}
                    completed = True
                else:
                    try:
                        detail = rr.json().get("detail", rr.text)
                    except Exception:  # noqa: BLE001
                        detail = rr.text
                    st.error(f"获取分析结果失败（HTTP {rr.status_code}）：{detail}")
                    st.session_state.analyze_job_id = None
                    st.session_state.analyze_poll_ui = {}
            else:
                st.session_state.analyze_poll_ui = {}
                st.warning(f"未知分析任务状态：{status}")
        except httpx.RequestError as e:
            _log_ui.warning("分析任务轮询请求失败: %s", e)
            st.error(f"分析轮询失败：{e}")

    def _translate() -> None:
        nonlocal completed
        tid = st.session_state.reader_translate_job_id
        if not tid:
            st.session_state.reader_poll_translate_ui = {}
            return
        elapsed_t = time.time() - float(st.session_state.reader_translate_job_started_at or 0)
        if elapsed_t > MAX_TRANSLATE_JOB_WAIT_SEC:
            st.session_state.reader_translate_job_id = None
            st.session_state.reader_poll_translate_ui = {}
            st.error("翻译等待超时，请重试。")
            return
        try:
            with httpx.Client(timeout=TIMEOUT_ANALYZE_JOB, trust_env=False) as client_s:
                r = client_s.get(f"{backend_url}/translate/job/{tid}")
            if r.status_code == 404:
                st.session_state.reader_translate_job_id = None
                st.session_state.reader_poll_translate_ui = {}
                st.warning("翻译任务已过期或不存在。")
                return
            if r.status_code != 200:
                try:
                    detail = r.json().get("detail", r.text)
                except Exception:  # noqa: BLE001
                    detail = r.text
                st.error(f"查询翻译任务失败（HTTP {r.status_code}）：{detail}")
                return
            job = r.json()
            status = job.get("status", "")
            prog = int(job.get("progress") or 0)
            if status in ("queued", "running"):
                st.session_state.reader_poll_translate_ui = {
                    "progress": prog,
                    "msg": (
                        "翻译：排队中…"
                        if status == "queued"
                        else "翻译：进行中…"
                    ),
                }
            elif status == "failed":
                _detail_err("翻译任务", job.get("error") or "翻译失败")
                st.session_state.reader_translate_job_id = None
                st.session_state.reader_poll_translate_ui = {}
            elif status == "done":
                ckey = st.session_state.reader_translate_cache_key or ""
                with httpx.Client(timeout=TIMEOUT_ANALYZE, trust_env=False) as client_l:
                    rr = client_l.get(f"{backend_url}/translate/result/{tid}")
                if rr.status_code == 200:
                    zh = str(rr.json().get("zh", "")).strip()
                    if ckey:
                        st.session_state.reader_translation_cache[ckey] = zh
                    st.session_state.reader_translate_job_id = None
                    st.session_state.reader_poll_translate_ui = {}
                    completed = True
                else:
                    try:
                        detail = rr.json().get("detail", rr.text)
                    except Exception:  # noqa: BLE001
                        detail = rr.text
                    st.error(f"获取翻译结果失败（HTTP {rr.status_code}）：{detail}")
                    st.session_state.reader_translate_job_id = None
                    st.session_state.reader_poll_translate_ui = {}
            else:
                st.session_state.reader_poll_translate_ui = {}
                st.warning(f"未知翻译任务状态：{status}")
        except httpx.RequestError as e:
            _log_ui.warning("翻译任务轮询请求失败: %s", e)
            st.error(f"翻译轮询失败：{e}")

    _index()
    _reading()
    _analyze()
    _translate()

    # 无进行中的索引任务时，从后端补齐其它论文的 index_ready（会话可能只更新了当前轮询篇）。
    if not st.session_state.index_job_id:
        pending_sync: list[str] = []
        for pid, paper in st.session_state.papers.items():
            if paper.get("index_ready"):
                continue
            if paper.get("index_job_id") or str(paper.get("paper_text", "")).strip():
                pending_sync.append(str(pid))
        if pending_sync:
            before_ready = {
                pid: bool(st.session_state.papers.get(pid, {}).get("index_ready"))
                for pid in pending_sync
            }
            _sync_papers_index_from_backend(pending_sync)
            if any(
                not before_ready.get(pid, False)
                and bool(st.session_state.papers.get(pid, {}).get("index_ready"))
                for pid in pending_sync
            ):
                completed = True

    return completed


def _render_background_jobs_expander() -> None:
    jobs_open = _has_background_jobs()
    with st.expander("后台任务状态（全局，页末统一轮询）", expanded=jobs_open):
        st.caption("切换模块不影响任务执行；进度由下方区域自动刷新。")
        if st.session_state.reader_translate_job_id:
            pt = st.session_state.reader_poll_translate_ui or {}
            st.progress(min(max(int(pt.get("progress") or 0), 0), 100) / 100.0)
            st.caption("翻译 · " + (pt.get("msg") or "已提交，等待状态更新…"))
        if st.session_state.analyze_job_id:
            pa = st.session_state.analyze_poll_ui or {}
            st.progress(min(max(int(pa.get("progress") or 0), 0), 100) / 100.0)
            st.caption("全文分析 · " + (pa.get("msg") or "已提交，等待状态更新…"))
        if st.session_state.reading_job_id:
            pr = st.session_state.reading_poll_ui or {}
            st.progress(min(max(int(pr.get("progress") or 0), 0), 100) / 100.0)
            st.caption("精读 · " + (pr.get("msg") or "已提交，等待状态更新…"))
        if st.session_state.index_job_id:
            pi = st.session_state.index_poll_ui or {}
            st.progress(min(max(int(pi.get("progress") or 0), 0), 100) / 100.0)
            st.caption("论文索引 · " + (pi.get("msg") or "已提交，等待状态更新…"))
        if not jobs_open:
            st.caption("当前无进行中的后台任务。")


def _background_jobs_poll_block() -> None:
    completed = _poll_background_jobs_once()
    _render_background_jobs_expander()
    if completed:
        st.rerun()


_fragment_deco = getattr(st, "fragment", None)
if _fragment_deco is not None:
    _background_jobs_poll_fragment = _fragment_deco(run_every=ANALYZE_POLL_INTERVAL)(
        _background_jobs_poll_block
    )
else:
    _background_jobs_poll_fragment = None


_render_llm_config_banner(backend_url)

# --- 健康检查 ---
if st.button("检查后端健康 (/health)"):
    url = f"{backend_url}/health"
    try:
        with httpx.Client(timeout=TIMEOUT_HEALTH, trust_env=False) as client:
            r = client.get(url)
            r.raise_for_status()
            data = r.json()
            st.success("后端响应正常")
            st.json(data)
            if not data.get("llm_configured", True):
                st.warning(
                    "后端已连通，但 `llm_configured` 为 false："
                    "请在 `.env` 配置 `OPENAI_API_KEY` 并重启 uvicorn。"
                )
    except httpx.HTTPStatusError as e:
        _log_ui.warning(
            "健康检查 HTTP 错误: %s %s",
            e.response.status_code,
            _http_detail(e.response)[:500],
        )
        hint = ""
        if e.response.status_code in (502, 503, 504):
            hint = (
                " （若你已启动 uvicorn 仍见此错误，多半是系统代理把本地请求转发到了公司代理；"
                "本页面已默认对本地后端关闭 `trust_env` 代理读取，若仍异常请检查 `.env` 里 `BACKEND_URL` "
                "或暂时关闭全局代理/VPN。）"
            )
        _api_err("健康检查", e.response.status_code, _http_detail(e.response) + hint)
    except httpx.RequestError as e:
        _log_ui.warning("健康检查无法连接 %s: %s", url, e)
        st.error(
            f"[健康检查] 无法连接 `{url}`。请先在该目录另开终端运行：\n\n"
            f"`uvicorn api.main:app --reload --port 8000`\n\n详情：{e}"
        )
else:
    st.info(
        "点击下方按钮测试与 FastAPI 的连通性。"
        f" 当前 `BACKEND_URL`：`{backend_url}`（可在 `.env` 中覆盖）。"
    )

st.divider()
st.subheader("抽取 PDF 正文（不经大模型）")


uploaded_files = st.file_uploader(
    "选择 PDF 文件（可多选）", type=["pdf"], accept_multiple_files=True, key="pdf_uploader"
)

if st.button("抽取正文", key="btn_extract"):
    if not uploaded_files:
        st.warning("请先选择 PDF 文件。")
    else:
        created_ids: list[str] = []
        post_url = f"{backend_url}/extract/file"

        with st.spinner("正在抽取 PDF 正文…"):
            with httpx.Client(timeout=TIMEOUT_EXTRACT, trust_env=False) as client:
                for uploaded in uploaded_files:
                    file_bytes = uploaded.getvalue()
                    paper_id = str(uuid.uuid4())
                    st.session_state.papers[paper_id] = _new_paper_entry(
                        paper_id=paper_id,
                        pdf_name=uploaded.name,
                        pdf_bytes=file_bytes,
                    )
                    created_ids.append(paper_id)

                    files = {
                        "file": (
                            uploaded.name,
                            file_bytes,
                            "application/pdf",
                        )
                    }
                    try:
                        r = client.post(post_url, files=files)
                    except httpx.RequestError as e:
                        _log_ui.warning("抽取正文请求失败 %s: %s", uploaded.name, e)
                        st.error(f"[抽取 PDF] {uploaded.name} 无法连接后端：{e}")
                        continue
                    if r.status_code != 200:
                        try:
                            err = r.json()
                            detail = err.get("detail", r.text)
                        except Exception:  # noqa: BLE001
                            detail = r.text
                        st.error(f"[抽取 PDF] {uploaded.name} 失败（HTTP {r.status_code}）：{detail}")
                        continue

                    data = r.json()
                    if data.get("warning"):
                        st.warning(f"[{uploaded.name}] {data['warning']}")

                    text = data.get("text", "")
                    page_offsets = data.get("page_offsets") or []
                    paper = st.session_state.papers[paper_id]
                    paper["paper_text"] = text
                    paper["page_offsets"] = page_offsets
                    inferred_len = len((text or "").strip())
                    paper["analyze_max_chars"] = min(100000, max(2000, inferred_len))
                    paper["reading_max_paper_chars"] = min(100000, max(2000, inferred_len))
                    paper["reader_current_page"] = 1
                    paper["reader_page_input"] = 1
                    paper["reader_nav_to_page"] = None
                    paper["reader_page_count"] = 0
                    paper["reader_page_text_cache"] = {}
                    paper["reader_translation_cache"] = {}
                    paper["reader_page_image_cache"] = {}
                    paper["waiting_vocab_cards"] = []
                    paper["waiting_vocab_offset"] = 0
                    paper["index_job_id"] = None
                    paper["index_ready"] = False
                    paper["index_chunk_count"] = 0

                    try:
                        ir = client.post(
                            f"{backend_url}/index/submit",
                            json=_index_submit_payload(paper_id, text, uploaded.name),
                        )
                        if ir.status_code == 200:
                            job_id = ir.json().get("job_id")
                            paper["index_job_id"] = job_id
                            if paper_id == st.session_state.current_paper_id or (
                                created_ids and created_ids[-1] == paper_id
                            ):
                                st.session_state.index_job_id = job_id
                                st.session_state.index_job_paper_id = paper_id
                                st.session_state.index_job_started_at = time.time()
                        else:
                            try:
                                detail = ir.json().get("detail", ir.text)
                            except Exception:  # noqa: BLE001
                                detail = ir.text
                            paper["index_error"] = str(detail)
                            st.warning(
                                f"[{uploaded.name}] 正文已抽取，但索引提交失败（HTTP {ir.status_code}）：{detail}"
                            )
                    except httpx.RequestError as e:
                        _log_ui.warning("索引提交请求失败 %s: %s", uploaded.name, e)
                        st.warning(f"[{uploaded.name}] 正文已抽取，但无法提交索引任务：{e}")

                    st.success(f"[{uploaded.name}] 抽取完成：共 {len(text)} 字")

        if created_ids:
            st.session_state.current_paper_id = created_ids[0]

        _bind_current_paper_to_session_state()

if st.session_state.papers:
    paper_ids = list(st.session_state.papers.keys())
    default_index = 0
    if st.session_state.current_paper_id in paper_ids:
        default_index = paper_ids.index(st.session_state.current_paper_id)
    st.caption(f"已加载论文：{len(paper_ids)} 篇")
    selected_id = st.radio(
        "切换当前论文",
        options=paper_ids,
        index=default_index,
        format_func=lambda pid: st.session_state.papers[pid]["pdf_name"],
        key="current_paper_picker",
    )
    # Persist active paper first, then switch binding to avoid losing unsynced outputs.
    previous_id = st.session_state.current_paper_id
    if previous_id and selected_id != previous_id:
        _persist_current_paper_from_session_state()
    st.session_state.current_paper_id = selected_id
    _bind_current_paper_to_session_state()

if st.session_state.paper_text:
    st.caption(f"当前会话已缓存论文文本：**{len(st.session_state.paper_text)}** 字符。")
    pid = _ensure_current_paper_id()
    if pid and pid in st.session_state.papers:
        paper = st.session_state.papers[pid]
        if paper.get("index_ready"):
            st.caption(
                f"RAG 索引：**已就绪**（{int(paper.get('index_chunk_count', 0))} chunks）"
            )
        elif st.session_state.index_job_id and st.session_state.index_job_paper_id == pid:
            poll = st.session_state.index_poll_ui or {}
            msg = poll.get("msg") or "索引任务进行中…"
            st.caption(f"RAG 索引：**{msg}**")
        elif paper.get("index_job_id"):
            st.caption("RAG 索引：**已提交，等待状态更新…**")
        else:
            st.caption("RAG 索引：**未建立**（抽取正文后会自动提交索引）")
    st.text_area("正文预览", value=st.session_state.paper_text[:PREVIEW_CHARS], height=420)

st.subheader("等待时背单词区")
if not st.session_state.paper_text.strip():
    st.info("请先抽取正文，随后可在此学习论文命中的词汇。")
else:
    col_refresh, col_next, col_size = st.columns([1, 1, 1])
    with col_refresh:
        refresh_vocab = st.button("刷新词单", key="btn_waiting_vocab_refresh")
    with col_next:
        next_group = st.button("下一组", key="btn_waiting_vocab_next")
    with col_size:
        show_count = st.slider(
            "每组词卡数",
            min_value=3,
            max_value=10,
            value=int(st.session_state.get("waiting_vocab_show_count", WAITING_VOCAB_DEFAULT_COUNT)),
            step=1,
            key="waiting_vocab_show_count",
        )

    if refresh_vocab or not st.session_state.waiting_vocab_cards:
        st.session_state.waiting_vocab_cards = _paper_vocab_cards(st.session_state.paper_text)
        st.session_state.waiting_vocab_offset = 0
        _persist_current_paper_from_session_state()

    cards = list(st.session_state.waiting_vocab_cards)
    if not cards:
        st.warning("词表已加载，但当前论文未匹配到可学习词。可尝试切换论文或点击“刷新词单”。")
    else:
        if next_group:
            st.session_state.waiting_vocab_offset = (
                int(st.session_state.waiting_vocab_offset) + int(show_count)
            ) % len(cards)
            _persist_current_paper_from_session_state()
        start = int(st.session_state.waiting_vocab_offset)
        st.caption(f"已匹配词汇：**{len(cards)}** 个")
        for i in range(int(show_count)):
            card = cards[(start + i) % len(cards)]
            st.markdown(f"**{card['word']}** · 论文出现约 {card['freq']} 次")
            st.markdown(f"- 词性/中文：{card['meaning']}")
            st.markdown(f"- 论文例句：{card['example']}")
            st.divider()

st.divider()


def _tab_reader_panel_impl():
    st.subheader("双栏阅读器")
    st.caption(
        "左侧按页渲染 PDF 图片，右侧显示整页中文翻译。"
        " 「翻译本页」为**流式输出**；亦可使用下方全局后台任务轮询查看旧式异步翻译。"
        " 若为扫描版 PDF，整页文本抽取可能较弱。"
    )

    if not st.session_state.pdf_bytes:
        st.info("请先在上方上传并抽取 PDF，之后可在此进行按页阅读与翻译。")
    else:
        # Apply deferred navigation target before instantiating widgets.
        nav_target = st.session_state.get("reader_nav_to_page")
        if isinstance(nav_target, int) and nav_target >= 1:
            st.session_state.reader_current_page = nav_target
            st.session_state.reader_page_input = nav_target
            st.session_state.reader_nav_to_page = None

        c_page, c_dpi, c_cache = st.columns([1, 1, 1])
        with c_page:
            st.number_input(
                "当前页码",
                min_value=1,
                step=1,
                key="reader_page_input",
            )
        with c_dpi:
            page_dpi = st.slider(
                "页面清晰度(DPI)", min_value=96, max_value=260, value=160, step=8
            )
        with c_cache:
            if st.button("清空阅读器缓存", key="btn_clear_reader_cache"):
                st.session_state.reader_page_text_cache = {}
                st.session_state.reader_translation_cache = {}
                st.session_state.reader_page_image_cache = {}
                st.success("已清空页图、页文本与翻译缓存。")

        nav_l, nav_m, nav_r = st.columns([1, 1, 2])
        with nav_l:
            if st.button("上一页", key="btn_prev_page"):
                st.session_state.reader_nav_to_page = max(
                    1, int(st.session_state.reader_page_input) - 1
                )
                st.rerun()
        with nav_m:
            if st.button("下一页", key="btn_next_page"):
                next_page = int(st.session_state.reader_page_input) + 1
                max_page = st.session_state.reader_page_count or next_page
                st.session_state.reader_nav_to_page = min(next_page, max_page)
                st.rerun()
        with nav_r:
            st.session_state.reader_current_page = int(st.session_state.reader_page_input)
            if st.session_state.reader_page_count:
                st.caption(f"已知总页数：**{st.session_state.reader_page_count}**")
            else:
                st.caption("总页数将在首次拉取页文本或渲染后更新。")

        left, right = st.columns([1, 1])
        with left:
            st.markdown("#### 原文页图")
            try:
                image = _fetch_page_image(st.session_state.reader_current_page, page_dpi)
                st.image(image, width="stretch")
            except RuntimeError as e:
                st.error(str(e))
            except httpx.RequestError as e:
                _log_ui.warning("阅读器页图请求失败: %s", e)
                st.error(f"[页图] 请求失败：{e}")

        with right:
            st.markdown("#### 中文页（整页翻译）")
            page_text = ""
            try:
                page_text, total = _fetch_page_text(st.session_state.reader_current_page)
                if total:
                    st.session_state.reader_page_count = total
            except RuntimeError as e:
                st.error(str(e))
            except httpx.RequestError as e:
                _log_ui.warning("阅读器页文本请求失败: %s", e)
                st.error(f"[页文] 请求失败：{e}")

            if not page_text.strip():
                st.warning("当前页未抽取到可用文本（可能是扫描页或图片页）。")
            else:
                page_cache_key = f"page::{st.session_state.reader_current_page}"
                rendered_stream_this_run = False
                if st.button("翻译本页", key="btn_translate_page"):
                    slot = st.empty()
                    pieces: list[str] = []
                    flush_chars = 40
                    staged = ""
                    stream_timeout = httpx.Timeout(connect=10.0, read=180.0, write=60.0, pool=10.0)
                    fallback_timeout = httpx.Timeout(connect=10.0, read=240.0, write=60.0, pool=10.0)

                    def _fallback_once() -> None:
                        with st.spinner("正在回退为一次性翻译…"):
                            with httpx.Client(timeout=fallback_timeout, trust_env=False) as client:
                                resp = client.post(
                                    f"{backend_url}/translate",
                                    json={"text": page_text, "mode": "page"},
                                )
                        if resp.status_code == 200:
                            final_zh = str(resp.json().get("zh", "")).strip()
                            if final_zh:
                                st.session_state.reader_translation_cache[page_cache_key] = final_zh
                                st.success("翻译完成（回退模式）。")
                            else:
                                st.warning("回退翻译返回为空。")
                        else:
                            _api_err("翻译本页（回退）", resp.status_code, _http_detail(resp))

                    try:
                        with st.spinner("正在流式翻译本页…"):
                            with httpx.Client(timeout=stream_timeout, trust_env=False) as client:
                                with client.stream(
                                    "POST",
                                    f"{backend_url}/translate/stream",
                                    json={"text": page_text, "mode": "page"},
                                ) as stream_resp:
                                    if stream_resp.status_code != 200:
                                        detail = _http_detail(stream_resp)
                                        if _is_api_key_error(stream_resp.status_code, detail):
                                            _api_err(
                                                "翻译本页",
                                                stream_resp.status_code,
                                                detail,
                                            )
                                            raise _ApiKeyConfigAbort()
                                        raise RuntimeError(
                                            f"流式接口失败（HTTP {stream_resp.status_code}）：{detail}"
                                        )
                                    for chunk in stream_resp.iter_text():
                                        if not chunk:
                                            continue
                                        pieces.append(chunk)
                                        staged += chunk
                                        if len(staged) >= flush_chars:
                                            slot.markdown(
                                                _render_page_like_html("".join(pieces)),
                                                unsafe_allow_html=True,
                                            )
                                            rendered_stream_this_run = True
                                            staged = ""
                        if staged:
                            slot.markdown(
                                _render_page_like_html("".join(pieces)),
                                unsafe_allow_html=True,
                            )
                            rendered_stream_this_run = True
                        final_zh = "".join(pieces).strip()
                        if final_zh:
                            st.session_state.reader_translation_cache[page_cache_key] = final_zh
                            st.success("流式翻译完成。")
                        else:
                            st.warning("流式翻译未返回内容。")
                    except httpx.RequestError as e:
                        _log_ui.warning("翻译本页流式请求失败: %s", e)
                        st.warning(f"流式翻译不可用，回退一次性接口。详情：{e}")
                        try:
                            _fallback_once()
                        except httpx.RequestError as ee:
                            _log_ui.warning("翻译本页回退请求失败: %s", ee)
                            st.error(f"[翻译本页（回退）] 无法连接后端。详情：{ee}")
                    except _ApiKeyConfigAbort:
                        pass
                    except RuntimeError as e:
                        st.warning(f"{e}，回退一次性接口。")
                        try:
                            _fallback_once()
                        except httpx.RequestError as ee:
                            _log_ui.warning("翻译本页回退请求失败: %s", ee)
                            st.error(f"[翻译本页（回退）] 无法连接后端。详情：{ee}")

                cached_zh = st.session_state.reader_translation_cache.get(page_cache_key)
                if cached_zh:
                    if not rendered_stream_this_run:
                        _render_page_like(cached_zh)
                else:
                    st.info("点击“翻译本页”后，这里会显示与左侧对应的整页中文内容。")



    _persist_current_paper_from_session_state()


def _tab_analyze_panel_impl():
    st.subheader("全文分析")
    st.caption(
        "基于会话中的 **论文正文** 调用大模型进行分析。"
        " 默认 **流式生成**；若输出失败会提示回退或报错。"
    )
    pid = _current_paper_id()
    if pid and st.session_state.papers.get(pid, {}).get("index_ready"):
        st.info("RAG 索引已就绪：填表与 PaperNote 将优先使用检索片段；未索引时仍从正文开头截断。")
    with st.expander("预览：填表输出模板", expanded=False):
        st.markdown(TABLE_TEMPLATE)
    with st.expander("预览：PaperNote 输出模板", expanded=False):
        st.markdown(PAPERNOTE_TEMPLATE)

    analyze_mode = st.radio(
        "分析深度",
        options=["full", "quick"],
        format_func=lambda x: "完整（更多关键句与段落对）" if x == "full" else "快速（较少条目）",
        horizontal=True,
        key="analyze_mode",
    )
    analyze_cap = st.number_input(
        "未建立 RAG 索引时的最大字符数（从正文开头截断）",
        min_value=2000,
        max_value=100000,
        step=1000,
        key="analyze_max_chars",
    )
    rendered_table_stream_this_run = False
    rendered_note_stream_this_run = False

    if st.button("生成填表结果", key="btn_analyze"):
        if not st.session_state.paper_text.strip():
            st.warning("请先在上方抽取 PDF 正文，或自行粘贴到会话（当前为空）。")
        else:
            try:
                payload = {
                    "paper_text": st.session_state.paper_text,
                    "mode": analyze_mode,
                    "max_input_chars": int(analyze_cap),
                    "paper_id": _current_paper_id(),
                    "title": str(st.session_state.get("pdf_name", "") or ""),
                }
                stream_slot = st.empty()
                stream_text: list[str] = []
                final_data: dict | None = None
                stream_timeout = httpx.Timeout(connect=10.0, read=240.0, write=60.0, pool=10.0)
                with st.spinner("正在流式生成填表结果…"):
                    with httpx.Client(timeout=stream_timeout, trust_env=False) as client:
                        with client.stream(
                            "POST",
                            f"{backend_url}/analyze/table/stream",
                            json=payload,
                        ) as r:
                            if r.status_code != 200:
                                _api_err("全文分析", r.status_code, _http_detail(r))
                            else:
                                for event in _iter_ndjson_events(r):
                                    et = event.get("type")
                                    if et == "delta":
                                        piece = str(event.get("text", ""))
                                        if piece:
                                            stream_text.append(piece)
                                            stream_slot.markdown("".join(stream_text))
                                            rendered_table_stream_this_run = True
                                    elif et == "final":
                                        final_data = event.get("data")
                                        break
                                    elif et == "error":
                                        _detail_err(
                                            "全文分析流式",
                                            str(event.get("detail", "未知错误")),
                                            status=503,
                                        )
                                        break
                if isinstance(final_data, dict):
                    table_md = str(final_data.get("table_markdown", ""))
                    st.session_state.analyze_table_markdown = table_md
                    pid = st.session_state.get("current_paper_id")
                    if pid and pid in st.session_state.papers:
                        st.session_state.papers[pid]["analyze_table_markdown"] = table_md
                    _persist_current_paper_from_session_state()
                    if final_data.get("context_mode") == "rag":
                        n = int(final_data.get("chunks_used", 0) or 0)
                        st.caption(f"本次填表基于 **RAG 检索**（{n} 个片段）。")
                    st.success("填表结果完成。")
            except httpx.RequestError as e:
                _log_ui.warning("全文分析填表流式请求失败: %s", e)
                st.error(f"[全文分析] 无法连接后端。详情：{e}")

    if st.session_state.analyze_table_markdown:
        if not rendered_table_stream_this_run:
            with st.expander("填表结果（Markdown 表格）", expanded=True):
                st.markdown(st.session_state.analyze_table_markdown)
        st.download_button(
            label="下载填表 Markdown",
            data=str(st.session_state.analyze_table_markdown).encode("utf-8"),
            file_name=f"{_current_paper_filename_prefix()}_table.md",
            mime="text/markdown",
            key="download_table_md",
        )

    if st.button("生成 PaperNote 笔记", key="btn_papernote"):
        if not st.session_state.paper_text.strip():
            st.warning("请先在上方抽取 PDF 正文，或自行粘贴到会话（当前为空）。")
        else:
            try:
                payload = {
                    "paper_text": st.session_state.paper_text,
                    "mode": analyze_mode,
                    "max_input_chars": int(analyze_cap),
                    "paper_id": _current_paper_id(),
                    "title": str(st.session_state.get("pdf_name", "") or ""),
                }
                stream_slot = st.empty()
                stream_text: list[str] = []
                final_data: dict | None = None
                note_timeout = httpx.Timeout(connect=10.0, read=240.0, write=60.0, pool=10.0)
                with st.spinner("正在流式生成 PaperNote 笔记…"):
                    with httpx.Client(timeout=note_timeout, trust_env=False) as client:
                        with client.stream(
                            "POST",
                            f"{backend_url}/analyze/papernote/stream",
                            json=payload,
                        ) as r:
                            if r.status_code != 200:
                                _api_err("PaperNote", r.status_code, _http_detail(r))
                            else:
                                for event in _iter_ndjson_events(r):
                                    et = event.get("type")
                                    if et == "delta":
                                        piece = str(event.get("text", ""))
                                        if piece:
                                            stream_text.append(piece)
                                            with stream_slot.container(border=True):
                                                st.markdown("".join(stream_text))
                                            rendered_note_stream_this_run = True
                                    elif et == "final":
                                        final_data = event.get("data")
                                        break
                                    elif et == "error":
                                        _detail_err(
                                            "PaperNote 流式",
                                            str(event.get("detail", "未知错误")),
                                            status=503,
                                        )
                                        break
                if isinstance(final_data, dict):
                    note_md = str(final_data.get("papernote_markdown", ""))
                    st.session_state.papernote_markdown = note_md
                    # Write-through to per-paper store immediately so “综合综述” can see it without switching.
                    pid = st.session_state.get("current_paper_id")
                    if pid and pid in st.session_state.papers:
                        st.session_state.papers[pid]["papernote_markdown"] = note_md
                    _persist_current_paper_from_session_state()
                    st.session_state.papernote_just_generated = True
                    if final_data.get("context_mode") == "rag":
                        n = int(final_data.get("chunks_used", 0) or 0)
                        st.caption(f"本次 PaperNote 基于 **RAG 检索**（{n} 个片段）。")
                    st.success("PaperNote 笔记完成。")
                    st.rerun()
            except httpx.RequestError as e:
                _log_ui.warning("PaperNote 流式请求失败: %s", e)
                st.error(f"[PaperNote] 无法连接后端。详情：{e}")

    if st.session_state.papernote_markdown and not rendered_note_stream_this_run:
        expand_note = bool(st.session_state.get("papernote_just_generated", False))
        with st.expander("PaperNote 笔记（Markdown）", expanded=expand_note):
            with st.container(border=True):
                st.markdown(st.session_state.papernote_markdown)
        st.download_button(
            label="下载 PaperNote Markdown",
            data=str(st.session_state.papernote_markdown).encode("utf-8"),
            file_name=f"{_current_paper_filename_prefix()}_papernote.md",
            mime="text/markdown",
            key="download_papernote_md",
        )
        if expand_note:
            st.session_state.papernote_just_generated = False




    _persist_current_paper_from_session_state()


def _tab_review_panel_impl():
    st.subheader("综合文献综述")
    st.caption(
        "汇总所选论文的 PaperNote；可选 **跨篇原文 RAG**，从各篇索引中检索片段补充 PaperNote。"
        " 请先为至少两篇论文生成 PaperNote。"
    )
    review_rag_default = load_rag_config().review_rag_enabled
    rendered_review_stream_this_run = False
    # Ensure currently opened paper's latest in-memory note is included in aggregation.
    _persist_current_paper_from_session_state()

    # Extra write-through: in fragment-rerun situations, the global note may update
    # but per-paper cache might not yet. Ensure we count the current paper correctly.
    active_pid = st.session_state.get("current_paper_id")
    active_note = st.session_state.get("papernote_markdown", "")
    if active_pid and active_pid in st.session_state.papers:
        if active_note and not str(st.session_state.papers[active_pid].get("papernote_markdown", "")):
            st.session_state.papers[active_pid]["papernote_markdown"] = active_note
            _persist_current_paper_from_session_state()

    available_notes: list[str] = []
    ready_ids: list[str] = []
    ready_names: list[str] = []
    missing_names: list[str] = []
    for pid in st.session_state.papers.keys():
        name = st.session_state.papers[pid].get("pdf_name", pid)
        note_md = st.session_state.papers[pid].get("papernote_markdown", "")
        if pid == active_pid and active_note and not str(note_md).strip():
            note_md = active_note
        if note_md and str(note_md).strip():
            available_notes.append(str(note_md))
            ready_ids.append(str(pid))
            ready_names.append(str(name))
        else:
            missing_names.append(str(name))

    if ready_names:
        st.caption("已具备 PaperNote 的论文：")
        st.write("、".join(ready_names))
    if missing_names:
        st.caption("尚未生成 PaperNote 的论文：")
        st.write("、".join(missing_names))

    selected_ids: list[str] = []
    if ready_ids:
        prev_ready_ids = set(st.session_state.get("review_selectable_papers", []))
        curr_ready_ids = set(ready_ids)
        current_selected = [
            pid
            for pid in st.session_state.get("review_selected_papers", [])
            if pid in curr_ready_ids
        ]
        # Auto-include newly available papers so users don't get stuck at <2 after fresh analyses.
        newly_available = [pid for pid in ready_ids if pid in (curr_ready_ids - prev_ready_ids)]
        merged_selected = current_selected + [pid for pid in newly_available if pid not in current_selected]
        if not merged_selected:
            merged_selected = list(ready_ids)
        st.session_state.review_selected_papers = merged_selected
        st.session_state.review_selectable_papers = list(ready_ids)

        selected_ids = st.multiselect(
            "勾选要参与综合综述的论文",
            options=ready_ids,
            format_func=lambda pid: st.session_state.papers[pid].get("pdf_name", pid),
            key="review_selected_papers",
        )

    selected_notes: list[str] = []
    for pid in selected_ids:
        note_md = st.session_state.papers.get(pid, {}).get("papernote_markdown", "")
        if note_md and str(note_md).strip():
            selected_notes.append(str(note_md))

    if len(selected_notes) < 2:
        st.info("当前可用于综述的 PaperNote 少于 2 篇。请先切换论文并生成 PaperNote 笔记。")
    else:
        st.caption(f"当前已勾选用于综述的 PaperNote：{len(selected_notes)} 篇")
        # 跨篇场景需各篇 index_ready；会话里可能只有当前论文被轮询更新，先从后端对齐。
        if selected_ids:
            _sync_papers_index_from_backend(list(selected_ids))
        all_selected_indexed = bool(selected_ids) and all(
            bool(st.session_state.papers.get(pid, {}).get("index_ready"))
            for pid in selected_ids
        )
        if all_selected_indexed:
            st.caption("所选论文均已建立 RAG 索引，可启用跨篇原文检索。")
        else:
            st.caption("跨篇原文检索需所选论文 **全部** 完成 RAG 索引。")
            missing_index = [
                str(st.session_state.papers.get(pid, {}).get("pdf_name", pid))
                for pid in selected_ids
                if not st.session_state.papers.get(pid, {}).get("index_ready")
            ]
            if missing_index:
                st.caption("尚未完成索引：" + "、".join(missing_index))
        use_rag_review = st.checkbox(
            "同时使用各篇原文检索片段（跨篇 RAG）",
            value=review_rag_default and all_selected_indexed,
            key="review_use_rag",
            disabled=not all_selected_indexed,
            help="在 PaperNote 之外，对每篇论文各检索若干原文 chunk 注入综述 prompt。",
        )
        review_rag_query = ""
        if use_rag_review and all_selected_indexed:
            review_rag_query = st.text_input(
                "跨篇检索关键词（可选）",
                value="",
                placeholder="留空则用默认宽检索：methods experiments dataset comparison …",
                key="review_rag_query",
            )
        if use_rag_review and not all_selected_indexed:
            st.warning("所选论文尚未全部完成索引，无法启用原文检索。")
        if st.button("生成综合文献综述", key="btn_review"):
            try:
                stream_slot = st.empty()
                stream_text = []
                final_data: dict | None = None
                review_timeout = httpx.Timeout(connect=10.0, read=240.0, write=60.0, pool=10.0)
                review_payload = {
                    "papernotes": selected_notes,
                    "paper_ids": selected_ids,
                    "paper_titles": [
                        str(st.session_state.papers.get(pid, {}).get("pdf_name", pid))
                        for pid in selected_ids
                    ],
                    "use_rag": bool(use_rag_review and all_selected_indexed),
                }
                if review_rag_query.strip():
                    review_payload["rag_query"] = review_rag_query.strip()
                with st.spinner("正在流式生成综合文献综述…"):
                    with httpx.Client(timeout=review_timeout, trust_env=False) as client:
                        with client.stream(
                            "POST",
                            f"{backend_url}/review/stream",
                            json=review_payload,
                        ) as r:
                            if r.status_code != 200:
                                _api_err("综合综述", r.status_code, _http_detail(r))
                            else:
                                for event in _iter_ndjson_events(r):
                                    et = event.get("type")
                                    if et == "delta":
                                        piece = str(event.get("text", ""))
                                        if piece:
                                            stream_text.append(piece)
                                            with stream_slot.container(border=True):
                                                st.markdown("".join(stream_text))
                                            rendered_review_stream_this_run = True
                                    elif et == "final":
                                        final_data = event.get("data")
                                        break
                                    elif et == "error":
                                        _detail_err(
                                            "综合综述流式",
                                            str(event.get("detail", "未知错误")),
                                            status=503,
                                        )
                                        break
                if isinstance(final_data, dict):
                    st.session_state.review_markdown = str(
                        final_data.get("review_markdown", "")
                    )
                    if final_data.get("use_rag") and final_data.get("context_mode") == "papernote_and_rag":
                        n = int(final_data.get("chunks_used", 0) or 0)
                        q = str(final_data.get("rag_query", "") or "")
                        st.caption(f"已注入跨篇原文检索片段 **{n}** 条。" + (f"检索词：`{q}`" if q else ""))
                    elif final_data.get("use_rag"):
                        st.warning("已请求跨篇 RAG，但未检索到原文片段，本次仅基于 PaperNote。")
                    st.success("综合文献综述完成。")
            except httpx.RequestError as e:
                _log_ui.warning("综合综述流式请求失败: %s", e)
                st.error(f"[综合综述] 无法连接后端。详情：{e}")

    if st.session_state.review_markdown and not rendered_review_stream_this_run:
        with st.expander("综合文献综述（Markdown）", expanded=True):
            with st.container(border=True):
                st.markdown(st.session_state.review_markdown)

    if st.session_state.review_markdown:
        selected_for_name = st.session_state.get("review_selected_papers", [])
        selected_stems: list[str] = []
        for pid in selected_for_name:
            if pid in st.session_state.papers:
                selected_stems.append(
                    _safe_name_stem(st.session_state.papers[pid].get("pdf_name", pid))
                )
        review_prefix = "_".join(selected_stems) if selected_stems else "review"
        st.download_button(
            label="下载综述 Markdown",
            data=str(st.session_state.review_markdown).encode("utf-8"),
            file_name=f"{review_prefix}_review.md",
            mime="text/markdown",
            key="download_review_md",
        )


def _tab_reading_panel_impl():
    st.subheader("精读建议")
    st.caption(
        "流程：**自然语言 → 结构化 JSON→ 结合论文摘录给出是否精读**。"
        " 后续推理**不直接使用**你的原始句子，只使用结构化结果。"
    )
    if _current_paper_id() and st.session_state.papers.get(_current_paper_id(), {}).get("index_ready"):
        st.info("RAG 索引已就绪：精读建议将优先使用检索片段；未索引时仍截断正文。")

    user_prompt = st.text_area(
        "想从这篇论文得到什么启发或内容？",
        height=120,
        key="user_reading_prompt",
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        do_structure = st.button("1 · 结构化需求", key="btn_structure")
    with col_b:
        do_recommend = st.button("2 · 生成精读建议", key="btn_recommend")
    with col_c:
        do_pipeline = st.button("一键：结构化 + 建议", key="btn_pipeline")

    max_chars = st.number_input(
        "未建立 RAG 索引时的最大论文字符数",
        min_value=2000,
        max_value=100000,
        step=1000,
        key="reading_max_paper_chars",
    )

    if do_structure:
        if not user_prompt.strip():
            st.warning("请先填写上面的阅读动机/需求。")
        else:
            try:
                with st.spinner("正在提交结构化需求任务…"):
                    with httpx.Client(timeout=30.0, trust_env=False) as client:
                        r = client.post(
                            f"{backend_url}/reading/structure-intent/submit",
                            json={"user_prompt": user_prompt.strip()},
                        )
                if r.status_code == 200:
                    st.session_state.reading_job_id = r.json().get("job_id")
                    st.session_state.reading_job_kind = "structure"
                    st.session_state.reading_job_started_at = time.time()
                    st.session_state.reading_job_paper_id = st.session_state.current_paper_id
                    st.success("已提交结构化任务…")
                    st.rerun()
                else:
                    _api_err("结构化需求", r.status_code, _http_detail(r))
            except httpx.RequestError as e:
                _log_ui.warning("精读结构化任务提交失败: %s", e)
                st.error(f"[结构化需求] 无法连接后端。详情：{e}")

    if do_recommend:
        if not st.session_state.reading_structured_intent:
            st.warning("请先点击「1 · 结构化需求」，或直接用「一键」。")
        else:
            try:
                payload = {
                    "structured_intent": st.session_state.reading_structured_intent,
                    "paper_text": st.session_state.paper_text,
                    "max_paper_chars": int(max_chars),
                    "paper_id": _current_paper_id(),
                }
                final_data = None
                stream_timeout = httpx.Timeout(connect=10.0, read=240.0, write=60.0, pool=10.0)
                with st.spinner("正在流式生成精读建议…"):
                    with httpx.Client(timeout=stream_timeout, trust_env=False) as client:
                        with client.stream(
                            "POST",
                            f"{backend_url}/reading/recommend/stream",
                            json=payload,
                        ) as r:
                            if r.status_code != 200:
                                _api_err("精读建议", r.status_code, _http_detail(r))
                            else:
                                for event in _iter_ndjson_events(r):
                                    et = event.get("type")
                                    if et == "delta":
                                        continue
                                    elif et == "final":
                                        final_data = event.get("data")
                                        break
                                    elif et == "error":
                                        _detail_err(
                                            "精读建议流式",
                                            str(event.get("detail", "未知错误")),
                                            status=503,
                                        )
                                        break
                if isinstance(final_data, dict):
                    st.session_state.reading_last_recommendation = final_data
                    pid = st.session_state.get("current_paper_id")
                    if pid and pid in st.session_state.papers:
                        st.session_state.papers[pid]["reading_last_recommendation"] = final_data
                    if final_data.get("context_mode") == "rag":
                        st.caption(
                            f"已使用 RAG 检索片段（{int(final_data.get('chunks_used', 0))} 个）。"
                        )
                    st.success("精读建议完成。")
            except httpx.RequestError as e:
                _log_ui.warning("精读建议流式请求失败: %s", e)
                st.error(f"[精读建议] 无法连接后端。详情：{e}")

    if do_pipeline:
        if not user_prompt.strip():
            st.warning("请先填写阅读动机/需求。")
        else:
            try:
                final_data = None
                stream_timeout = httpx.Timeout(connect=10.0, read=300.0, write=60.0, pool=10.0)
                with st.spinner("正在流式执行一键精读…"):
                    with httpx.Client(timeout=stream_timeout, trust_env=False) as client:
                        with client.stream(
                            "POST",
                            f"{backend_url}/reading/advise/stream",
                            json={
                                "user_prompt": user_prompt.strip(),
                                "paper_text": st.session_state.paper_text,
                                "max_paper_chars": int(max_chars),
                                "paper_id": _current_paper_id(),
                            },
                        ) as r:
                            if r.status_code != 200:
                                _api_err("一键精读", r.status_code, _http_detail(r))
                            else:
                                for event in _iter_ndjson_events(r):
                                    et = event.get("type")
                                    if et == "stage" and event.get("name") == "structured_intent_ready":
                                        data = event.get("data")
                                        if isinstance(data, dict):
                                            st.session_state.reading_structured_intent = data
                                    elif et == "delta":
                                        continue
                                    elif et == "final":
                                        final_data = event.get("data")
                                        break
                                    elif et == "error":
                                        _detail_err(
                                            "一键精读流式",
                                            str(event.get("detail", "未知错误")),
                                            status=503,
                                        )
                                        break
                if isinstance(final_data, dict):
                    st.session_state.reading_structured_intent = final_data.get("structured_intent")
                    st.session_state.reading_last_recommendation = {
                        "recommendation": final_data.get("recommendation"),
                        "paper_chars_used": final_data.get("paper_chars_used", 0),
                        "context_mode": final_data.get("context_mode"),
                        "chunks_used": final_data.get("chunks_used", 0),
                        "sources": final_data.get("sources", []),
                    }
                    if final_data.get("context_mode") == "rag":
                        st.caption(
                            f"已使用 RAG 检索片段（{int(final_data.get('chunks_used', 0))} 个）。"
                        )
                    st.success("一键精读完成。")
            except httpx.RequestError as e:
                _log_ui.warning("一键精读流式请求失败: %s", e)
                st.error(f"[一键精读] 无法连接后端。详情：{e}")

    if st.session_state.reading_last_recommendation:
        body = st.session_state.reading_last_recommendation
        used = body.get("paper_chars_used", 0)
        mode_label = "RAG 检索片段" if body.get("context_mode") == "rag" else "正文截断"
        st.caption(f"上下文来源：**{mode_label}**（约 {used} 字符）。")
        if body.get("context_mode") == "rag":
            st.caption(f"已使用 RAG 检索片段（{int(body.get('chunks_used', 0))} 个）。")
        with st.expander("精读建议正文", expanded=True):
            st.markdown(_fmt_recommendation(body))
        st.download_button(
            label="下载精读建议 Markdown",
            data=_recommendation_to_markdown(body).encode("utf-8"),
            file_name=f"{_current_paper_filename_prefix()}_reading.md",
            mime="text/markdown",
            key="download_reading_md",
        )

    _persist_current_paper_from_session_state()


def _tab_rag_panel_impl():
    st.subheader("论文问答")
    st.caption(
        "基于当前论文的 **混合检索索引** 回答问题，避免全文截断遗漏。"
        " 默认 **流式输出**。"
    )

    pid = _ensure_current_paper_id()
    if not pid:
        st.info("请先在上方上传并抽取 PDF 正文。")
        _persist_current_paper_from_session_state()
        return

    paper = st.session_state.papers.get(pid, {})
    if paper.get("index_job_id") and not st.session_state.get("index_job_id"):
        st.session_state.index_job_id = paper["index_job_id"]
        st.session_state.index_job_paper_id = pid
        if not st.session_state.get("index_job_started_at"):
            st.session_state.index_job_started_at = time.time()

    _sync_paper_index_from_backend(pid)
    paper = st.session_state.papers.get(pid, {})
    index_ready = bool(paper.get("index_ready"))
    chunk_count = int(paper.get("index_chunk_count", 0) or 0)

    index_error = str(paper.get("index_error", "") or "").strip()
    if index_ready:
        st.caption(f"索引状态：**已就绪**（{chunk_count} chunks）")
    elif st.session_state.index_job_id and st.session_state.index_job_paper_id == pid:
        poll = st.session_state.index_poll_ui or {}
        st.warning(poll.get("msg") or "索引任务进行中，请稍候再提问。")
    elif index_error:
        st.error(f"索引失败：{index_error}")
    else:
        st.warning("当前论文尚未建立 RAG 索引。抽取正文后会自动提交索引，请等待索引完成。")

    if not index_ready and not (
        st.session_state.index_job_id and st.session_state.index_job_paper_id == pid
    ):
        if st.button("重新提交索引", key="btn_rag_retry_index"):
            text = str(st.session_state.get("paper_text", "") or "").strip()
            if len(text) < 20:
                st.warning("论文正文过短或为空，请先在上方抽取 PDF。")
            else:
                try:
                    with httpx.Client(timeout=30.0, trust_env=False) as client:
                        ir = client.post(
                            f"{backend_url}/index/submit",
                            json=_index_submit_payload(
                                pid,
                                text,
                                str(paper.get("pdf_name", "") or ""),
                            ),
                        )
                    if ir.status_code == 200:
                        job_id = ir.json().get("job_id")
                        paper["index_job_id"] = job_id
                        paper["index_error"] = ""
                        st.session_state.index_job_id = job_id
                        st.session_state.index_job_paper_id = pid
                        st.session_state.index_job_started_at = time.time()
                        st.success("已重新提交索引任务。")
                        st.rerun()
                    else:
                        err = _http_detail(ir)
                        paper["index_error"] = err
                        _api_err("重新索引", ir.status_code, err)
                except httpx.RequestError as e:
                    st.error(f"无法连接后端：{e}")

    rag_query = st.text_area(
        "向当前论文提问",
        height=100,
        placeholder="例如：本文的主要贡献是什么？使用了哪些数据集？",
        key="rag_query_input",
    )

    rag_mode = st.radio(
        "问答模式",
        options=["标准", "深度（Agentic）"],
        horizontal=True,
        key="rag_mode",
        help="标准模式：一次检索 + 流式回答。深度模式：范围判断 → 检索 → 相关性评估 → 必要时改写重检，适合模糊问题。",
    )
    agentic_mode = rag_mode.startswith("深度")

    col_k, col_hybrid = st.columns(2)
    with col_k:
        rag_top_k = st.slider("检索片段数 top_k", min_value=1, max_value=20, value=8, key="rag_top_k")
    with col_hybrid:
        rag_use_hybrid = st.checkbox("混合检索（向量 + BM25）", value=True, key="rag_use_hybrid")

    rendered_rag_stream_this_run = False
    if st.button("提问", key="btn_rag_ask", disabled=not index_ready):
        if not rag_query.strip():
            st.warning("请先输入问题。")
        else:
            payload = {
                "paper_id": pid,
                "query": rag_query.strip(),
                "top_k": int(rag_top_k),
                "use_hybrid": bool(rag_use_hybrid),
            }
            stream_slot = st.empty()
            stream_text: list[str] = []
            final_data: dict | None = None
            stream_timeout = httpx.Timeout(connect=10.0, read=TIMEOUT_ASK, write=60.0, pool=10.0)
            try:
                if agentic_mode:
                    with st.spinner("深度模式：范围判断、检索与推理中（可能较慢）…"):
                        with httpx.Client(timeout=stream_timeout, trust_env=False) as client:
                            r = client.post(f"{backend_url}/ask-agentic", json=payload)
                        if r.status_code == 409:
                            st.error(f"论文尚未索引：{_http_detail(r)}")
                        elif r.status_code != 200:
                            _api_err("论文问答（深度）", r.status_code, _http_detail(r))
                        else:
                            final_data = r.json()
                            answer = str(final_data.get("answer", ""))
                            with stream_slot.container(border=True):
                                st.markdown(answer)
                            rendered_rag_stream_this_run = True
                else:
                    with st.spinner("正在检索并流式生成回答…"):
                        with httpx.Client(timeout=stream_timeout, trust_env=False) as client:
                            with client.stream(
                                "POST",
                                f"{backend_url}/ask/stream",
                                json=payload,
                            ) as r:
                                if r.status_code == 409:
                                    st.error(f"论文尚未索引：{_http_detail(r)}")
                                elif r.status_code != 200:
                                    _api_err("论文问答", r.status_code, _http_detail(r))
                                else:
                                    for event in _iter_ndjson_events(r):
                                        et = event.get("type")
                                        if et == "delta":
                                            piece = str(event.get("text", ""))
                                            if piece:
                                                stream_text.append(piece)
                                                with stream_slot.container(border=True):
                                                    st.markdown("".join(stream_text))
                                                rendered_rag_stream_this_run = True
                                        elif et == "final":
                                            final_data = event.get("data")
                                            break
                                        elif et == "error":
                                            detail = str(event.get("detail", "未知错误"))
                                            status = event.get("status")
                                            if status == 409:
                                                st.error(f"论文尚未索引：{detail}")
                                            else:
                                                _detail_err(
                                                    "论文问答流式",
                                                    detail,
                                                    status=status,
                                                )
                                            break
                if isinstance(final_data, dict):
                    answer = str(final_data.get("answer", ""))
                    sources = final_data.get("sources") or []
                    search_mode = str(final_data.get("search_mode", "") or "")
                    reasoning = final_data.get("reasoning_steps") or []
                    retrieval_attempts = int(final_data.get("retrieval_attempts", 0) or 0)
                    st.session_state.rag_last_answer = answer
                    st.session_state.rag_last_sources = sources
                    st.session_state.rag_last_search_mode = search_mode
                    st.session_state.rag_last_reasoning = reasoning
                    st.session_state.rag_last_retrieval_attempts = retrieval_attempts
                    st.session_state.rag_last_mode_label = rag_mode
                    if pid in st.session_state.papers:
                        st.session_state.papers[pid]["rag_last_answer"] = answer
                        st.session_state.papers[pid]["rag_last_sources"] = sources
                        st.session_state.papers[pid]["rag_last_search_mode"] = search_mode
                        st.session_state.papers[pid]["rag_last_reasoning"] = reasoning
                        st.session_state.papers[pid]["rag_last_retrieval_attempts"] = retrieval_attempts
                    chunks_used = int(final_data.get("chunks_used", 0) or 0)
                    mode_label = "深度" if agentic_mode else "标准"
                    extra = f"，检索轮次 {retrieval_attempts}" if agentic_mode and retrieval_attempts else ""
                    st.success(
                        f"回答完成（{mode_label}模式，检索 {chunks_used} 个片段，模式：{search_mode or '—'}{extra}）。"
                    )
            except httpx.RequestError as e:
                _log_ui.warning("论文问答请求失败: %s", e)
                st.error(f"[论文问答] 无法连接后端。详情：{e}")

    last_answer = str(st.session_state.get("rag_last_answer", "") or "")

    if last_answer and not rendered_rag_stream_this_run:
        with st.expander("上次回答", expanded=True):
            with st.container(border=True):
                st.markdown(last_answer)

    _persist_current_paper_from_session_state()


tab_options = ["双栏阅读器", "全文分析", "综合综述", "精读建议", "论文问答"]
if "active_module" not in st.session_state:
    st.session_state.active_module = "双栏阅读器"

segmented = getattr(st, "segmented_control", None)
if segmented is not None:
    active_module = segmented(
        "模块导航",
        options=tab_options,
        selection_mode="single",
        key="active_module",
    )
else:
    active_module = st.radio(
        "模块导航",
        options=tab_options,
        horizontal=True,
        key="active_module",
    )

if active_module == "双栏阅读器":
    _tab_reader_panel_impl()
elif active_module == "全文分析":
    _tab_analyze_panel_impl()
elif active_module == "综合综述":
    _tab_review_panel_impl()
elif active_module == "论文问答":
    _tab_rag_panel_impl()
else:
    _tab_reading_panel_impl()

_persist_current_paper_from_session_state()

if _has_background_jobs() and _background_jobs_poll_fragment is not None:
    _background_jobs_poll_fragment()
else:
    if _has_background_jobs() and _poll_background_jobs_once():
        st.rerun()
    _render_background_jobs_expander()
