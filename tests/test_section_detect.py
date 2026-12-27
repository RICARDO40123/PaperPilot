"""Tests for academic section detection."""

from services.section_detect import detect_sections, section_at_offset


def test_detect_numbered_method_heading():
    text = (
        "Abstract\nSome abstract.\n\n"
        "1. Introduction\nIntro text.\n\n"
        "3. Method\nWe use focal loss and dice loss.\n"
    )
    sections = detect_sections(text)
    titles = [s.title for s in sections]
    assert "Introduction" in titles or any("Introduction" in t for t in titles)
    assert any("Method" in t for t in titles)


def test_section_at_offset():
    text = "1. Introduction\nIntro.\n\n3. Method\nLoss function here."
    sections = detect_sections(text)
    method_offset = text.find("Loss")
    title = section_at_offset(method_offset, sections)
    assert title is not None
    assert "Method" in title
