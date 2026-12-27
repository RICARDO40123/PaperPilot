"""Tests for section-aware chunking."""

from services.chunking import TextChunker, chunk_paper


def test_empty_text_returns_no_chunks():
    chunks = chunk_paper("", "paper-1")
    assert chunks == []


def test_short_text_single_chunk():
    text = " ".join(f"word{i}" for i in range(50))
    chunks = chunk_paper(text, "paper-2")
    assert len(chunks) == 1
    assert chunks[0].paper_id == "paper-2"
    assert chunks[0].chunk_id == "paper-2_0"


def test_sliding_window_overlap():
    chunker = TextChunker(chunk_size=20, overlap_size=5, min_chunk_size=10)
    words = [f"w{i}" for i in range(60)]
    text = " ".join(words)
    chunks = chunker.chunk_text(text, "paper-3")
    assert len(chunks) >= 3
    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())
    assert first_words.intersection(second_words)
    assert chunks[1].metadata.overlap_with_previous == 5


def test_markdown_sections_assign_section_title():
    intro = " ".join(f"intro{i}" for i in range(120))
    method = " ".join(f"method{i}" for i in range(120))
    text = f"# Introduction\n\n{intro}\n\n## Method\n\n{method}"
    chunks = chunk_paper(text, "paper-4", title="Demo Paper")
    assert len(chunks) >= 2
    titles = {c.metadata.section_title for c in chunks if c.metadata.section_title}
    assert any("Method" in (title or "") for title in titles)


def test_large_text_produces_many_chunks():
    text = " ".join(f"token{i}" for i in range(15000))
    chunks = chunk_paper(text, "paper-5")
    assert len(chunks) > 20
