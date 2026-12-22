import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.reranking import CrossEncoderReranker, rerank
from rag_from_scratch.search import ScoredChunk


class FakeReranker:
    """Scores a text by how often the query appears in it."""

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        return np.array([text.count(query) for text in texts], dtype=float)


def _hits(*texts: str) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk=Chunk(source=Path("notes.txt"), text=text, position=i), score=0.5)
        for i, text in enumerate(texts)
    ]


def test_rerank_orders_by_the_new_score():
    hits = _hits("a green door", "a lamp and a lamp", "one lamp")

    result = rerank("lamp", hits, FakeReranker(), top_k=2)

    assert [hit.chunk.position for hit in result] == [1, 2]
    assert [hit.score for hit in result] == [2.0, 1.0]


def test_rerank_keeps_the_given_order_on_ties():
    result = rerank("lamp", _hits("red", "blue", "green"), FakeReranker(), top_k=5)

    assert [hit.chunk.text for hit in result] == ["red", "blue", "green"]


def test_rerank_without_hits_does_not_call_the_reranker():
    def fail(pairs):
        raise AssertionError("should not be called")

    assert rerank("lamp", [], CrossEncoderReranker(predict_fn=fail), top_k=3) == []


def test_cross_encoder_scores_query_and_text_pairs():
    seen = []

    def predict(pairs):
        seen.extend(pairs)
        return [0.1, 0.9]

    scores = CrossEncoderReranker(predict_fn=predict).score("lamp", ["red", "blue"])

    assert seen == [("lamp", "red"), ("lamp", "blue")]
    assert scores.tolist() == [0.1, 0.9]


def test_cross_encoder_loads_the_model_once(monkeypatch):
    loaded = []

    class FakeCrossEncoder:
        def __init__(self, name):
            loaded.append(name)

        def predict(self, pairs):
            return np.zeros(len(pairs))

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeCrossEncoder)
    )
    reranker = CrossEncoderReranker(model_name="small-model")
    assert loaded == []

    reranker.score("lamp", ["red"])
    reranker.score("lamp", ["blue"])

    assert loaded == ["small-model"]
