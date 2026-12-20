from pathlib import Path

import pytest

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.fusion import reciprocal_rank_fusion
from rag_from_scratch.search import ScoredChunk


def _hit(position: int, score: float = 1.0) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(source=Path("doc.md"), text=f"text {position}", position=position), score=score)


def test_chunk_in_both_lists_beats_chunk_in_one():
    first = [_hit(0), _hit(1)]
    second = [_hit(2), _hit(1)]

    results = reciprocal_rank_fusion([first, second], top_k=3)

    assert [r.chunk.position for r in results] == [1, 0, 2]


def test_score_is_sum_of_reciprocal_ranks():
    results = reciprocal_rank_fusion([[_hit(0)], [_hit(1), _hit(0)]], top_k=2, k=10)

    assert results[0].chunk.position == 0
    assert results[0].score == pytest.approx(1 / 11 + 1 / 12)


def test_respects_top_k():
    results = reciprocal_rank_fusion([[_hit(0), _hit(1), _hit(2)]], top_k=2)

    assert [r.chunk.position for r in results] == [0, 1]


def test_empty_rankings_give_empty_result():
    assert reciprocal_rank_fusion([[], []], top_k=3) == []


def test_negative_k_is_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[_hit(0)]], top_k=1, k=-1)
