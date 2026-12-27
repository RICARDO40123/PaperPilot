"""Tests for page offset mapping."""

from models.rag import ChunkMetadata, PageOffset, PaperChunk
from services.page_map import attach_page_numbers, pages_for_char_range


def test_pages_for_char_range_single_page():
    offsets = [PageOffset(page=1, start_char=0, end_char=100)]
    assert pages_for_char_range(10, 50, offsets) == (1, 1)


def test_pages_for_char_range_spans_two_pages():
    offsets = [
        PageOffset(page=1, start_char=0, end_char=100),
        PageOffset(page=2, start_char=102, end_char=200),
    ]
    assert pages_for_char_range(90, 110, offsets) == (1, 2)


def test_attach_page_numbers_to_chunks():
    full_text = "page one text\n\npage two text with enough length"
    offsets = [
        PageOffset(page=1, start_char=0, end_char=13),
        PageOffset(page=2, start_char=15, end_char=len(full_text)),
    ]
    chunks = [
        PaperChunk(
            chunk_id="p1_0",
            paper_id="p1",
            text="page two text with enough length",
            metadata=ChunkMetadata(chunk_index=0),
        )
    ]
    updated = attach_page_numbers(chunks, full_text, offsets)
    assert updated[0].metadata.page_start == 2
    assert updated[0].metadata.page_end == 2
