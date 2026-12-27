"""Detect academic section headings in plain PDF-extracted text."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SECTION_NAMES = (
    "abstract",
    "introduction",
    "related work",
    "background",
    "preliminaries",
    "method",
    "methods",
    "methodology",
    "approach",
    "model",
    "experiment",
    "experiments",
    "experimental setup",
    "results",
    "discussion",
    "conclusion",
    "conclusions",
    "references",
    "acknowledgment",
    "acknowledgement",
)

# Numbered headings: "3. Method", "3.1 Experiments", "IV. RESULTS"
_NUMBERED_HEADING_RE = re.compile(
    r"^(\d+(?:\.\d+)*\.?|[IVXLC]+)\s+([A-Za-z][A-Za-z\s\-]{1,60})$",
    re.MULTILINE,
)

# Standalone known section titles (line-only)
_STANDALONE_RE = re.compile(
    r"^(" + "|".join(re.escape(s) for s in _SECTION_NAMES) + r")\s*$",
    re.IGNORECASE | re.MULTILINE,
)


@dataclass(frozen=True)
class SectionSpan:
    title: str
    start_char: int


def _normalize_title(raw: str) -> str:
    title = raw.strip()
    if not title:
        return ""
    return title[0].upper() + title[1:] if len(title) > 1 else title.upper()


def detect_sections(full_text: str) -> list[SectionSpan]:
    """Return section headings with start offsets in full_text."""
    if not full_text or not full_text.strip():
        return []

    found: dict[int, str] = {}

    for match in _NUMBERED_HEADING_RE.finditer(full_text):
        title = _normalize_title(match.group(2))
        if title and len(title) <= 80:
            found[match.start()] = title

    for match in _STANDALONE_RE.finditer(full_text):
        title = _normalize_title(match.group(1))
        if title:
            found[match.start()] = title

    return [
        SectionSpan(title=title, start_char=offset)
        for offset, title in sorted(found.items(), key=lambda item: item[0])
    ]


def section_at_offset(offset: int, sections: list[SectionSpan]) -> str | None:
    """Return the section title active at the given character offset."""
    if offset < 0 or not sections:
        return None
    active: str | None = None
    for section in sections:
        if section.start_char <= offset:
            active = section.title
        else:
            break
    return active
