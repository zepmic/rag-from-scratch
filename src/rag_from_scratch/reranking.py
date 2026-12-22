"""Reorder search hits with a model that reads the query and a chunk together."""

from typing import Callable, Protocol

import numpy as np

from rag_from_scratch.search import ScoredChunk


class Reranker(Protocol):
    """Something that scores how well each text answers a query, higher is better."""

    def score(self, query: str, texts: list[str]) -> np.ndarray: ...


class CrossEncoderReranker:
    """Reranker backed by a sentence-transformers cross-encoder, imported and loaded
    on first use so the package is only required when this class is actually used."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        predict_fn: Callable[[list[tuple[str, str]]], np.ndarray] | None = None,
    ):
        self.model_name = model_name
        self._predict_fn = predict_fn

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        if self._predict_fn is None:
            import sentence_transformers

            self._predict_fn = sentence_transformers.CrossEncoder(self.model_name).predict
        return np.asarray(self._predict_fn([(query, text) for text in texts]))


def rerank(query: str, hits: list[ScoredChunk], reranker: Reranker, top_k: int) -> list[ScoredChunk]:
    """Return up to top_k of the hits, best first by the reranker's score, which replaces
    the search score. Ties keep the order of the hits."""
    if not hits:
        return []
    scores = reranker.score(query, [hit.chunk.text for hit in hits])
    order = np.argsort(-scores, kind="stable")[:top_k]
    return [ScoredChunk(chunk=hits[i].chunk, score=float(scores[i])) for i in order]
