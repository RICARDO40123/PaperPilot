"""Section-aware text chunking for RAG indexing."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from models.rag import ChunkMetadata, PaperChunk
from services.rag_config import load_rag_config
from services.section_detect import detect_sections, section_at_offset

_log = logging.getLogger("paperpilot.chunking")

_WORD_RE = re.compile(r"\S+")
_MD_SECTION_RE = re.compile(r"^#{1,3}\s+(.+?)\s*$", re.MULTILINE)


def _split_into_words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _word_char_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def _attach_section_titles(chunks: list[PaperChunk], full_text: str) -> list[PaperChunk]:
    sections = detect_sections(full_text)
    if not sections:
        return chunks
    updated: list[PaperChunk] = []
    for chunk in chunks:
        title = section_at_offset(chunk.metadata.start_char, sections)
        if not title:
            updated.append(chunk)
            continue
        meta = chunk.metadata.model_copy(update={"section_title": title})
        updated.append(chunk.model_copy(update={"metadata": meta}))
    return updated


def _reconstruct_text(words: list[str]) -> str:
    return " ".join(words)


def _make_chunk_id(paper_id: str, chunk_index: int) -> str:
    return f"{paper_id}_{chunk_index}"


def _to_paper_chunk(
    *,
    paper_id: str,
    chunk_index: int,
    text: str,
    metadata: ChunkMetadata,
) -> PaperChunk:
    return PaperChunk(
        chunk_id=_make_chunk_id(paper_id, chunk_index),
        paper_id=paper_id,
        text=text,
        metadata=metadata,
    )


def _parse_markdown_sections(full_text: str) -> dict[str, str]:
    """Split on markdown headings (# / ## / ###) when no structured sections provided."""
    matches = list(_MD_SECTION_RE.finditer(full_text))
    if len(matches) < 2:
        return {}

    sections: dict[str, str] = {}
    for i, match in enumerate(matches):
        title = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(full_text)
        content = full_text[start:end].strip()
        if title and content:
            sections[title] = content
    return sections


def _parse_sections(sections: Any) -> dict[str, str]:
    if isinstance(sections, dict):
        return {str(k): str(v) for k, v in sections.items() if str(v).strip()}
    if isinstance(sections, list):
        result: dict[str, str] = {}
        for i, section in enumerate(sections):
            if isinstance(section, dict):
                title = section.get("title", section.get("heading", f"Section {i + 1}"))
                content = section.get("content", section.get("text", ""))
                result[str(title)] = str(content)
            else:
                result[f"Section {i + 1}"] = str(section)
        return result
    if isinstance(sections, str):
        try:
            parsed = json.loads(sections)
            return _parse_sections(parsed)
        except json.JSONDecodeError:
            _log.warning("Failed to parse sections JSON")
    return {}


def _is_metadata_section(section_title: str) -> bool:
    title_lower = section_title.lower().strip()
    indicators = (
        "content",
        "header",
        "authors",
        "author",
        "affiliation",
        "email",
        "arxiv",
        "preprint",
        "submitted",
        "received",
        "accepted",
    )
    if title_lower in indicators or len(title_lower) < 5:
        return True
    for indicator in indicators:
        if indicator in title_lower and len(title_lower) < 20:
            return True
    return False


def _is_duplicate_abstract(content: str, abstract: str, abstract_words: set[str]) -> bool:
    content_lower = content.lower().strip()
    abstract_lower = abstract.lower().strip()
    if not abstract_lower:
        return False
    if abstract_lower in content_lower or content_lower in abstract_lower:
        return True
    content_words = set(content_lower.split())
    if len(abstract_words) > 10:
        overlap = len(abstract_words.intersection(content_words))
        if overlap / len(abstract_words) > 0.8:
            return True
    return False


def _is_metadata_content(content: str) -> bool:
    content_lower = content.lower()
    patterns = (
        "@",
        "arxiv:",
        "university",
        "institute",
        "department",
        "college",
        "gmail.com",
        "edu",
        "ac.uk",
        "preprint",
    )
    word_count = len(content.split())
    if word_count < 30:
        hits = sum(1 for pattern in patterns if pattern in content_lower)
        if hits >= 2:
            return True
    return False


def _filter_sections(sections_dict: dict[str, str], abstract: str) -> dict[str, str]:
    filtered: dict[str, str] = {}
    abstract_words = set(abstract.lower().split())
    for section_title, section_content in sections_dict.items():
        content_str = str(section_content).strip()
        if not content_str:
            continue
        if _is_metadata_section(section_title):
            continue
        if _is_duplicate_abstract(content_str, abstract, abstract_words):
            continue
        if len(content_str.split()) < 20 and _is_metadata_content(content_str):
            continue
        filtered[section_title] = content_str
    return filtered


class TextChunker:
    def __init__(self, chunk_size: int, overlap_size: int, min_chunk_size: int) -> None:
        if overlap_size >= chunk_size:
            raise ValueError("overlap_size must be less than chunk_size")
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.min_chunk_size = min_chunk_size

    def chunk_text(self, text: str, paper_id: str) -> list[PaperChunk]:
        if not text or not text.strip():
            _log.warning("Empty text for paper_id=%s", paper_id)
            return []

        words = _split_into_words(text)
        word_spans = _word_char_spans(text)
        if len(words) < self.min_chunk_size:
            if not words:
                return []
            end_char = word_spans[-1][1] if word_spans else len(text)
            chunks = [
                _to_paper_chunk(
                    paper_id=paper_id,
                    chunk_index=0,
                    text=_reconstruct_text(words),
                    metadata=ChunkMetadata(
                        chunk_index=0,
                        start_char=word_spans[0][0] if word_spans else 0,
                        end_char=end_char,
                        word_count=len(words),
                        overlap_with_previous=0,
                        overlap_with_next=0,
                    ),
                )
            ]
            return _attach_section_titles(chunks, text)

        chunks: list[PaperChunk] = []
        chunk_index = 0
        current_position = 0

        while current_position < len(words):
            chunk_start = current_position
            chunk_end = min(current_position + self.chunk_size, len(words))
            chunk_words = words[chunk_start:chunk_end]
            chunk_text = _reconstruct_text(chunk_words)

            start_char = word_spans[chunk_start][0] if chunk_start < len(word_spans) else 0
            end_char = word_spans[chunk_end - 1][1] if chunk_end > 0 and word_spans else len(text)
            overlap_with_previous = min(self.overlap_size, chunk_start) if chunk_start > 0 else 0
            overlap_with_next = self.overlap_size if chunk_end < len(words) else 0

            chunks.append(
                _to_paper_chunk(
                    paper_id=paper_id,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    metadata=ChunkMetadata(
                        chunk_index=chunk_index,
                        start_char=start_char,
                        end_char=end_char,
                        word_count=len(chunk_words),
                        overlap_with_previous=overlap_with_previous,
                        overlap_with_next=overlap_with_next,
                    ),
                )
            )
            current_position += self.chunk_size - self.overlap_size
            chunk_index += 1
            if chunk_end >= len(words):
                break

        return _attach_section_titles(chunks, text)

    def _create_section_chunk(
        self,
        chunk_text: str,
        section_title: str,
        chunk_index: int,
        paper_id: str,
    ) -> PaperChunk:
        return _to_paper_chunk(
            paper_id=paper_id,
            chunk_index=chunk_index,
            text=chunk_text,
            metadata=ChunkMetadata(
                chunk_index=chunk_index,
                start_char=0,
                end_char=len(chunk_text),
                word_count=len(chunk_text.split()),
                overlap_with_previous=0,
                overlap_with_next=0,
                section_title=section_title,
            ),
        )

    def _create_combined_chunk(
        self,
        header: str,
        small_sections: list[tuple[str, str, int]],
        existing_chunks: list[PaperChunk],
        paper_id: str,
    ) -> list[PaperChunk]:
        if not small_sections:
            return []

        combined_content = []
        total_words = 0
        for section_title, content, word_count in small_sections:
            combined_content.append(f"Section: {section_title}\n\n{content}")
            total_words += word_count

        section_sep = "\n\n"
        combined_text = f"{header}{section_sep.join(combined_content)}"
        if total_words + len(header.split()) < 200 and existing_chunks:
            prev_chunk = existing_chunks[-1]
            merged_text = f"{prev_chunk.text}{section_sep}{section_sep.join(combined_content)}"
            prev_title = prev_chunk.metadata.section_title or "Combined"
            existing_chunks[-1] = _to_paper_chunk(
                paper_id=paper_id,
                chunk_index=prev_chunk.metadata.chunk_index,
                text=merged_text,
                metadata=ChunkMetadata(
                    chunk_index=prev_chunk.metadata.chunk_index,
                    start_char=0,
                    end_char=len(merged_text),
                    word_count=len(merged_text.split()),
                    overlap_with_previous=0,
                    overlap_with_next=0,
                    section_title=f"{prev_title} + Combined",
                ),
            )
            return []

        titles = [title for title, _, _ in small_sections]
        combined_title = " + ".join(titles[:3])
        if len(titles) > 3:
            combined_title += f" + {len(titles) - 3} more"
        return [self._create_section_chunk(combined_text, combined_title, len(existing_chunks), paper_id)]

    def _split_large_section(
        self,
        full_section_text: str,
        header: str,
        section_title: str,
        base_chunk_index: int,
        paper_id: str,
    ) -> list[PaperChunk]:
        section_only = full_section_text[len(header) :]
        traditional_chunks = self.chunk_text(section_only, paper_id)
        enhanced: list[PaperChunk] = []
        for i, chunk in enumerate(traditional_chunks):
            enhanced_text = f"{header}{chunk.text}"
            enhanced.append(
                _to_paper_chunk(
                    paper_id=paper_id,
                    chunk_index=base_chunk_index + i,
                    text=enhanced_text,
                    metadata=ChunkMetadata(
                        chunk_index=base_chunk_index + i,
                        start_char=chunk.metadata.start_char,
                        end_char=chunk.metadata.end_char + len(header),
                        word_count=len(enhanced_text.split()),
                        overlap_with_previous=chunk.metadata.overlap_with_previous,
                        overlap_with_next=chunk.metadata.overlap_with_next,
                        section_title=f"{section_title} (Part {i + 1})",
                    ),
                )
            )
        return enhanced

    def _chunk_by_sections(
        self,
        title: str,
        abstract: str,
        paper_id: str,
        sections: dict[str, str],
    ) -> list[PaperChunk]:
        sections_dict = _filter_sections(sections, abstract)
        if not sections_dict:
            return []

        header = f"{title}\n\nAbstract: {abstract}\n\n" if title or abstract else ""
        chunks: list[PaperChunk] = []
        small_sections: list[tuple[str, str, int]] = []
        section_items = list(sections_dict.items())

        for i, (section_title, section_content) in enumerate(section_items):
            content_str = str(section_content) if section_content else ""
            section_words = len(content_str.split())

            if section_words < 100:
                small_sections.append((section_title, content_str, section_words))
                next_is_large = (
                    i == len(section_items) - 1
                    or len(str(section_items[i + 1][1]).split()) >= 100
                )
                if next_is_large:
                    chunks.extend(
                        self._create_combined_chunk(header, small_sections, chunks, paper_id)
                    )
                    small_sections = []
            elif section_words <= 800:
                chunk_text = f"{header}Section: {section_title}\n\n{content_str}"
                chunks.append(
                    self._create_section_chunk(chunk_text, section_title, len(chunks), paper_id)
                )
            else:
                section_text = f"Section: {section_title}\n\n{content_str}"
                full_section_text = f"{header}{section_text}"
                chunks.extend(
                    self._split_large_section(
                        full_section_text,
                        header,
                        section_title,
                        len(chunks),
                        paper_id,
                    )
                )
        return chunks

    def chunk_paper(
        self,
        full_text: str,
        paper_id: str,
        *,
        title: str = "",
        abstract: str = "",
        sections: Any = None,
    ) -> list[PaperChunk]:
        resolved_sections = _parse_sections(sections) if sections else _parse_markdown_sections(full_text)
        if resolved_sections:
            try:
                section_chunks = self._chunk_by_sections(title, abstract, paper_id, resolved_sections)
                if section_chunks:
                    _log.info(
                        "Created %s section-based chunks for paper_id=%s",
                        len(section_chunks),
                        paper_id,
                    )
                    return section_chunks
            except Exception as exc:  # noqa: BLE001
                _log.warning("Section chunking failed for paper_id=%s: %s", paper_id, exc)

        chunks = self.chunk_text(full_text, paper_id)
        return _attach_section_titles(chunks, full_text) if chunks else chunks


def chunk_paper(
    full_text: str,
    paper_id: str,
    *,
    title: str = "",
    abstract: str = "",
    sections: Any = None,
) -> list[PaperChunk]:
    cfg = load_rag_config()
    chunker = TextChunker(
        chunk_size=cfg.chunk_size,
        overlap_size=cfg.chunk_overlap,
        min_chunk_size=cfg.min_chunk_size,
    )
    return chunker.chunk_paper(
        full_text,
        paper_id,
        title=title,
        abstract=abstract,
        sections=sections,
    )
