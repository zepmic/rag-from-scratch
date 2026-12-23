"""Pick hits that match the query but differ from each other, with maximal marginal relevance."""

import numpy as np

from rag_from_scratch.embeddings import Embedder
from rag_from_scratch.search import ScoredChunk, cosine_similarity


def maximal_marginal_relevance(
    query: str, hits: list[ScoredChunk], embedder: Embedder, top_k: int, lambda_mult: float = 0.5
) -> list[ScoredChunk]:
    """Return up to top_k of the hits in the order they are picked. Each step takes the hit with
    the highest lambda_mult * similarity to the query minus (1 - lambda_mult) * similarity to the
    closest hit already picked. 1 ranks by the query alone, lower values penalize repeats more.
    The hits keep their search score; ties keep the order of the hits."""
    if not 0 <= lambda_mult <= 1:
        raise ValueError("lambda_mult must be between 0 and 1")
    if not hits or top_k <= 0:
        return []
    vectors = embedder.embed([hit.chunk.text for hit in hits])
    relevance = cosine_similarity(vectors, embedder.embed([query])[0])
    redundancy = np.full(len(hits), -np.inf)
    picked: list[int] = []
    remaining = list(range(len(hits)))
    while remaining and len(picked) < top_k:
        penalty = redundancy[remaining] if picked else 0.0
        gains = lambda_mult * relevance[remaining] - (1 - lambda_mult) * penalty
        best = remaining.pop(int(np.argmax(gains)))
        picked.append(best)
        redundancy = np.maximum(redundancy, cosine_similarity(vectors, vectors[best]))
    return [hits[i] for i in picked]
