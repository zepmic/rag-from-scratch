from pathlib import Path

import pytest

from rag_from_scratch.chunking import (
    chunk_by_sentences,
    chunk_documents,
    chunk_documents_by_sentences,
    chunk_text,
    find_section_headings,
    split_into_paragraphs,
    split_into_sentences,
)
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


def test_chunk_documents_numbers_chunks_per_document():
    documents = [
        Document(path=Path("terms.txt"), text="one two three four"),
        Document(path=Path("notes.md"), text="five six"),
    ]

    chunks = chunk_documents(documents, chunk_size=2)

    assert [chunk.position for chunk in chunks] == [0, 1, 0]


def test_find_section_headings():
    text = "Intro text.\n\n# Fees\nFees are due monthly.\n\n## Redemption\nTen units minimum."

    headings = find_section_headings(text)

    assert headings == [(2, "Fees"), (8, "Redemption")]


def test_find_section_headings_without_headings():
    assert find_section_headings("Just plain text, no headings.") == []


def test_chunk_documents_tags_chunks_with_section_heading():
    documents = [
        Document(
            path=Path("terms.md"),
            text="# Fees\nFees are due every month without exception.\n\n"
            "# Redemption\nTen units are the redemption minimum right now.",
        )
    ]

    chunks = chunk_documents(documents, chunk_size=6)

    assert [chunk.heading for chunk in chunks] == ["Fees", "Fees", "Redemption", "Redemption"]


def test_chunk_documents_heading_is_none_without_headings():
    documents = [Document(path=Path("terms.txt"), text="one two three four")]

    chunks = chunk_documents(documents, chunk_size=2)

    assert [chunk.heading for chunk in chunks] == [None, None]


def test_split_into_paragraphs():
    text = "First paragraph, one sentence.\n\nSecond paragraph.\nStill the same paragraph."

    paragraphs = split_into_paragraphs(text)

    assert paragraphs == [
        "First paragraph, one sentence.",
        "Second paragraph.\nStill the same paragraph.",
    ]


def test_split_into_paragraphs_ignores_extra_blank_lines():
    text = "One.\n\n\n\nTwo."

    assert split_into_paragraphs(text) == ["One.", "Two."]


def test_split_into_sentences():
    text = "Fees are due monthly. Redemption needs ten units! Is that clear?"

    sentences = split_into_sentences(text)

    assert sentences == [
        "Fees are due monthly.",
        "Redemption needs ten units!",
        "Is that clear?",
    ]


def test_chunk_by_sentences_keeps_sentences_whole():
    text = "Fees are due monthly. Redemption needs ten units. Custody is in London."

    chunks = chunk_by_sentences(text, max_words=5)

    assert chunks == [
        "Fees are due monthly.",
        "Redemption needs ten units.",
        "Custody is in London.",
    ]


def test_chunk_by_sentences_groups_short_sentences():
    text = "Fees are due. Custody is safe."

    chunks = chunk_by_sentences(text, max_words=10)

    assert chunks == ["Fees are due. Custody is safe."]


def test_chunk_by_sentences_does_not_mix_paragraphs():
    text = "Fees are due.\n\nCustody is safe."

    chunks = chunk_by_sentences(text, max_words=10)

    assert chunks == ["Fees are due.", "Custody is safe."]


def test_chunk_by_sentences_keeps_long_sentence_as_its_own_chunk():
    text = "This single sentence has more than three words in it."

    chunks = chunk_by_sentences(text, max_words=3)

    assert chunks == ["This single sentence has more than three words in it."]


def test_chunk_by_sentences_empty_string():
    assert chunk_by_sentences("", max_words=5) == []


def test_chunk_by_sentences_rejects_invalid_max_words():
    with pytest.raises(ValueError):
        chunk_by_sentences("one two", max_words=0)


def test_chunk_documents_by_sentences_keeps_source_path():
    documents = [
        Document(path=Path("terms.txt"), text="Fees are due. Custody is safe."),
        Document(path=Path("notes.md"), text="Redemption needs ten units."),
    ]

    chunks = chunk_documents_by_sentences(documents, max_words=4)

    assert [(chunk.source, chunk.text) for chunk in chunks] == [
        (Path("terms.txt"), "Fees are due."),
        (Path("terms.txt"), "Custody is safe."),
        (Path("notes.md"), "Redemption needs ten units."),
    ]


def test_chunk_documents_by_sentences_numbers_chunks_per_document():
    documents = [
        Document(path=Path("terms.txt"), text="Fees are due. Custody is safe."),
        Document(path=Path("notes.md"), text="Redemption needs ten units."),
    ]

    chunks = chunk_documents_by_sentences(documents, max_words=4)

    assert [chunk.position for chunk in chunks] == [0, 1, 0]


def test_chunk_documents_by_sentences_tags_chunks_with_section_heading():
    documents = [
        Document(
            path=Path("terms.md"),
            text="# Fees\nFees are due monthly.\n\n# Redemption\nTen units are required.",
        )
    ]

    chunks = chunk_documents_by_sentences(documents, max_words=10)

    assert [chunk.heading for chunk in chunks] == ["Fees", "Redemption"]
