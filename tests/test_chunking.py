from pathlib import Path

import pytest

from rag_from_scratch.chunking import chunk_documents, chunk_text
from rag_from_scratch.loading import Document


def test_chunk_text_without_overlap():
    text = "one two three four five six"

    chunks = chunk_text(text, chunk_size=2)

    assert chunks == ["one two", "three four", "five six"]


def test_chunk_text_with_overlap():
    text = "one two three four five"

    chunks = chunk_text(text, chunk_size=3, overlap=1)

    assert chunks == ["one two three", "three four five"]


def test_chunk_text_last_chunk_is_shorter():
    text = "one two three four five"

    chunks = chunk_text(text, chunk_size=2)

    assert chunks == ["one two", "three four", "five"]


def test_chunk_text_shorter_than_chunk_size():
    chunks = chunk_text("one two", chunk_size=5)

    assert chunks == ["one two"]


def test_chunk_text_empty_string():
    assert chunk_text("", chunk_size=3) == []


def test_chunk_text_rejects_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("one two", chunk_size=0)


def test_chunk_text_rejects_overlap_not_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("one two three", chunk_size=2, overlap=2)


def test_chunk_documents_keeps_source_path():
    documents = [
        Document(path=Path("terms.txt"), text="one two three four"),
        Document(path=Path("notes.md"), text="five six"),
    ]

    chunks = chunk_documents(documents, chunk_size=2)

    assert [(chunk.source, chunk.text) for chunk in chunks] == [
        (Path("terms.txt"), "one two"),
        (Path("terms.txt"), "three four"),
        (Path("notes.md"), "five six"),
    ]
