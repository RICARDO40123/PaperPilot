"""Map text character offsets to PDF page numbers."""

from __future__ import annotations

from models.rag import PageOffset, PaperChunk


def pages_for_char_range(
    start: int,
    end: int,
    page_offsets: list[PageOffset],
) -> tuple[int | None, int | None]:
    if not page_offsets or end <= start:
        return None, None
    matched = [
        item.page
        for item in page_offsets
        if item.end_char > start and item.start_char < end
    ]
    if not matched:
        return None, None
    return min(matched), max(matched)


def _collapse_whitespace(text: str) -> str:
    return " ".join(text.split())


def _find_with_normalized_haystack(needle: str, haystack: str) -> int:
    """Find needle in haystack allowing whitespace differences."""
    pos = haystack.find(needle)
    if pos >= 0:
        return pos
    norm_needle = _collapse_whitespace(needle)
    if len(norm_needle) < 20:
        return -1
    norm_hay = _collapse_whitespace(haystack)
    norm_pos = norm_hay.find(norm_needle)
    if norm_pos < 0:
        return -1
    # Map approximate position back to original by scanning collapsed prefix length
    collapsed_count = 0
    for i, ch in enumerate(haystack):
        if collapsed_count >= norm_pos:
            return i
        if not ch.isspace():
            collapsed_count += 1
        elif collapsed_count > 0 and (i + 1 >= len(haystack) or not haystack[i + 1].isspace()):
            collapsed_count += 1
    return 0


def locate_chunk_span(chunk_text: str, full_text: str) -> tuple[int, int] | None:
    """Find chunk position in full_text; try progressively shorter prefixes."""
    stripped = chunk_text.strip()
    if not stripped or not full_text:
        return None
    for size in (240, 160, 80, 40):
        needle = stripped[:size]
        if len(needle) < 20:
            break
        pos = _find_with_normalized_haystack(needle, full_text)
        if pos >= 0:
            return pos, min(pos + len(stripped), len(full_text))
    return None


def attach_page_numbers(
    chunks: list[PaperChunk],
    full_text: str,
    page_offsets: list[PageOffset],
) -> list[PaperChunk]:
    if not page_offsets:
        return chunks

    updated: list[PaperChunk] = []
    for chunk in chunks:
        page_start: int | None = None
        page_end: int | None = None
        span = locate_chunk_span(chunk.text, full_text)
        if span:
            page_start, page_end = pages_for_char_range(span[0], span[1], page_offsets)
        elif chunk.metadata.end_char > chunk.metadata.start_char:
            page_start, page_end = pages_for_char_range(
                chunk.metadata.start_char,
                chunk.metadata.end_char,
                page_offsets,
            )
        meta = chunk.metadata.model_copy(
            update={"page_start": page_start, "page_end": page_end},
        )
        updated.append(chunk.model_copy(update={"metadata": meta}))
    return updated
