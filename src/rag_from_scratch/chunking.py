"""Split documents into overlapping chunks of a fixed number of words."""

from dataclasses import dataclass
from pathlib import Path

from rag_from_scratch.loading import Document


@dataclass
class Chunk:
    """A piece of a document's text, with a reference back to its source."""

    source: Path
    text: str


def chunk_text(text: str, chunk_size: int, overlap: int = 0) -> list[str]:
    """Split text into chunks of chunk_size words each, where consecutive
    chunks share the last overlap words of the previous chunk."""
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
        chunks.append(" ".join(words[start : start + chunk_size]))
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_documents(documents: list[Document], chunk_size: int, overlap: int = 0) -> list[Chunk]:
    """Split each document's text into overlapping chunks."""
    chunks = []
    for document in documents:
        for text in chunk_text(document.text, chunk_size, overlap):
            chunks.append(Chunk(source=document.path, text=text))
    return chunks
