from pathlib import Path

import numpy as np
import pytest

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.mmr import maximal_marginal_relevance
from rag_from_scratch.search import ScoredChunk


class TableEmbedder:
    """Looks up a fixed vector for each text."""

    vectors = {
        "lamp": [1.0, 0.0],
        "desk lamp": [0.8, 0.6],
        "desk lamp again": [0.8, 0.6],
        "floor lamp": [0.6, -0.8],
    }

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([self.vectors[text] for text in texts])


def _hits(*texts: str) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk=Chunk(source=Path("notes.txt"), text=text, position=i), score=0.5)
        for i, text in enumerate(texts)
    ]


def _texts(hits: list[ScoredChunk]) -> list[str]:
    return [hit.chunk.text for hit in hits]


def test_a_duplicate_gives_way_to_a_different_hit():
    hits = _hits("desk lamp", "desk lamp again", "floor lamp")

    result = maximal_marginal_relevance("lamp", hits, TableEmbedder(), top_k=2)

    assert _texts(result) == ["desk lamp", "floor lamp"]


def test_lambda_one_ranks_by_the_query_alone():
    hits = _hits("floor lamp", "desk lamp", "desk lamp again")

    result = maximal_marginal_relevance("lamp", hits, TableEmbedder(), top_k=3, lambda_mult=1.0)

    assert _texts(result) == ["desk lamp", "desk lamp again", "floor lamp"]


def test_returns_each_hit_at_most_once_and_unchanged():
    hits = _hits("desk lamp", "desk lamp again")

    result = maximal_marginal_relevance("lamp", hits, TableEmbedder(), top_k=5)

    assert result == hits


@pytest.mark.parametrize("hits, top_k", [([], 3), (_hits("desk lamp"), 0)])
def test_nothing_to_pick_returns_an_empty_list(hits, top_k):
    assert maximal_marginal_relevance("lamp", hits, TableEmbedder(), top_k=top_k) == []


@pytest.mark.parametrize("lambda_mult", [-0.1, 1.1])
def test_lambda_outside_the_range_is_rejected(lambda_mult):
    with pytest.raises(ValueError):
        maximal_marginal_relevance("lamp", [], TableEmbedder(), top_k=1, lambda_mult=lambda_mult)
