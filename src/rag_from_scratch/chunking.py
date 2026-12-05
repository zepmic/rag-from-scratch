"""Split documents into overlapping chunks of a fixed number of words."""

import re
from dataclasses import dataclass
from pathlib import Path

from rag_from_scratch.loading import Document


@dataclass
class Chunk:
    """A piece of a document's text, with a reference back to its source."""

    source: Path
    text: str
    position: int
    heading: str | None = None


HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)


def find_section_headings(text: str) -> list[tuple[int, str]]:
    """Find markdown-style section headings ('# Title') in text, returning for
    each heading the index of its first word together with its title."""
    headings = []
    for match in HEADING_PATTERN.finditer(text):
        word_index = len(text[: match.start()].split())
        headings.append((word_index, match.group(1).strip()))
    return headings


def _heading_at(headings: list[tuple[int, str]], word_index: int) -> str | None:
    """Return the title of the last heading starting at or before word_index."""
    heading = None
    for start, title in headings:
        if start > word_index:
            break
        heading = title
    return heading


def chunk_text(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Split text into chunks of chunk_size words each, where consecutive
    chunks share the last overlap words of the previous chunk."""
    return [chunk for _, chunk in _chunk_words_with_starts(text, chunk_size, overlap)]


def _chunk_words_with_starts(text: str, chunk_size: int, overlap: int) -> list[tuple[int, str]]:
    """Like chunk_text, but also returns the word index each chunk starts at."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append((start, " ".join(words[start : start + chunk_size])))
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_documents(documents: list[Document], chunk_size: int, overlap: int = 0) -> list[Chunk]:
    """Split each document's text into overlapping chunks."""
    chunks = []
    for document in documents:
        headings = find_section_headings(document.text)
        for position, (start, text) in enumerate(
            _chunk_words_with_starts(document.text, chunk_size, overlap)
        ):
            chunks.append(
                Chunk(
                    source=document.path,
                    text=text,
                    position=position,
                    heading=_heading_at(headings, start),
                )
            )
    return chunks


def split_into_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs, separated by one or more blank lines."""
    paragraphs = re.split(r"\n\s*\n", text.strip())
    return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]


def split_into_sentences(text: str) -> list[str]:
    """Split a paragraph into sentences, splitting after '.', '!' or '?' followed by whitespace."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence for sentence in sentences if sentence]


def chunk_by_sentences(text: str, max_words: int) -> list[str]:
    """Split text into chunks of whole sentences, with at most max_words words per
    chunk, never mixing sentences from different paragraphs in one chunk."""
    return [chunk for _, chunk in _chunk_sentences_with_starts(text, max_words)]


def _chunk_sentences_with_starts(text: str, max_words: int) -> list[tuple[int, str]]:
    """Like chunk_by_sentences, but also returns the word index each chunk starts at."""
    if max_words <= 0:
        raise ValueError("max_words must be positive")

    chunks = []
    word_index = 0
    for paragraph in split_into_paragraphs(text):
        current: list[str] = []
        current_words = 0
        current_start = word_index
        for sentence in split_into_sentences(paragraph):
            sentence_words = len(sentence.split())
            if current and current_words + sentence_words > max_words:
                chunks.append((current_start, " ".join(current)))
                current = []
                current_words = 0
                current_start = word_index
            current.append(sentence)
            current_words += sentence_words
            word_index += sentence_words
        if current:
            chunks.append((current_start, " ".join(current)))
    return chunks


def chunk_documents_by_sentences(documents: list[Document], max_words: int) -> list[Chunk]:
    """Split each document's text into chunks of whole sentences, grouped by paragraph."""
    chunks = []
    for document in documents:
        headings = find_section_headings(document.text)
        for position, (start, text) in enumerate(
            _chunk_sentences_with_starts(document.text, max_words)
        ):
            chunks.append(
                Chunk(
                    source=document.path,
                    text=text,
                    position=position,
                    heading=_heading_at(headings, start),
                )
            )
    return chunks
