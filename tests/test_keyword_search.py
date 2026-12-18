from pathlib import Path

import pytest

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.keyword_search import BM25Index, tokenize


def _chunk(text: str, position: int = 0) -> Chunk:
    return Chunk(source=Path("doc.md"), text=text, position=position)


def test_tokenize_lowercases_and_drops_punctuation():
    assert tokenize("Fees, due: 10 Units!") == ["fees", "due", "10", "units"]


def test_rare_term_has_higher_idf_than_common_term():
    index = BM25Index([_chunk("red apple"), _chunk("red pear"), _chunk("red plum blue")])

    assert index.idf["blue"] > index.idf["red"]
    assert index.idf["red"] > 0


def test_search_ranks_chunk_with_query_terms_first():
    chunks = [_chunk("the cat sat on the mat"), _chunk("a dog ran in the park")]

    results = BM25Index(chunks).search("dog park", top_k=2)

    assert [r.chunk for r in results] == [chunks[1]]
    assert results[0].score > 0


def test_search_skips_chunks_without_matching_terms():
    index = BM25Index([_chunk("alpha beta"), _chunk("gamma delta")])

    assert index.search("omega", top_k=5) == []


def test_search_respects_top_k():
    index = BM25Index([_chunk("tea one"), _chunk("tea two"), _chunk("tea three")])

    assert len(index.search("tea", top_k=2)) == 2


def test_repeated_term_raises_score_but_saturates():
    chunks = [_chunk("tea x x x x"), _chunk("tea tea x x x"), _chunk("tea tea tea tea x")]

    scores = BM25Index(chunks, b=0).score("tea")

    assert scores[0] < scores[1] < scores[2]
    assert scores[1] - scores[0] > scores[2] - scores[1]


def test_k1_zero_ignores_term_counts():
    chunks = [_chunk("tea x"), _chunk("tea tea tea x"), _chunk("coffee x")]

    scores = BM25Index(chunks, k1=0).score("tea")

    assert scores[0] == pytest.approx(scores[1])


def test_b_controls_length_normalization():
    short = _chunk("tea x")
    long = _chunk("tea " + "filler " * 20)

    no_norm = BM25Index([short, long], b=0).score("tea")
    full_norm = BM25Index([short, long], b=1).score("tea")

    assert no_norm[0] == pytest.approx(no_norm[1])
    assert full_norm[0] > full_norm[1]


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        BM25Index([], k1=-1)
    with pytest.raises(ValueError):
        BM25Index([], b=1.5)


def test_empty_index_returns_nothing():
    assert BM25Index([]).search("anything", top_k=3) == []
