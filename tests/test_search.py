from pathlib import Path

import numpy as np
import pytest

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.embeddings import HashEmbedder
from rag_from_scratch.search import VectorIndex


def _chunk(text: str, position: int = 0) -> Chunk:
    return Chunk(source=Path("doc.md"), text=text, position=position)


def test_build_embeds_each_chunk():
    chunks = [_chunk("fees are due monthly"), _chunk("custody is in London")]

    index = VectorIndex.build(chunks, HashEmbedder(dimensions=32))

    assert index.vectors.shape == (2, 32)


def test_search_ranks_most_similar_chunk_first():
    chunks = [
        _chunk("fees are due every month without exception"),
        _chunk("redemption needs ten units of gold"),
    ]
    embedder = HashEmbedder(dimensions=64)
    index = VectorIndex.build(chunks, embedder)
    query_vector = embedder.embed(["what fees are due this month"])[0]

    results = index.search(query_vector, top_k=2)

    assert results[0].chunk is chunks[0]
    assert results[0].score >= results[1].score


def test_search_respects_top_k():
    chunks = [_chunk("one"), _chunk("two"), _chunk("three")]
    embedder = HashEmbedder(dimensions=16)
    index = VectorIndex.build(chunks, embedder)

    results = index.search(embedder.embed(["one"])[0], top_k=1)

    assert len(results) == 1


def test_search_scores_are_cosine_similarity():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
    index = VectorIndex(chunks=[_chunk("a"), _chunk("b")], vectors=vectors)

    results = index.search(np.array([1.0, 0.0]), top_k=2)

    assert results[0].chunk.text == "a"
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.0)


def test_search_handles_zero_vector_query_without_division_error():
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])
    index = VectorIndex(chunks=[_chunk("a"), _chunk("b")], vectors=vectors)

    results = index.search(np.array([0.0, 0.0]), top_k=2)

    assert all(result.score == 0.0 for result in results)


def test_build_rejects_mismatched_chunks_and_vectors():
    with pytest.raises(ValueError):
        VectorIndex(chunks=[_chunk("a")], vectors=np.zeros((2, 4)))


def test_saved_index_loads_with_the_same_chunks_and_results(tmp_path):
    chunks = [
        Chunk(source=Path("a.md"), text="red apples", position=0, heading="Fruit"),
        Chunk(source=Path("b.md"), text="blue boats", position=0),
    ]
    embedder = HashEmbedder()
    index = VectorIndex.build(chunks, embedder)
    index.save(tmp_path / "index")

    loaded = VectorIndex.load(tmp_path / "index")

    query = embedder.embed(["red apples"])[0]
    assert loaded.chunks == chunks
    assert loaded.search(query, top_k=2) == index.search(query, top_k=2)
