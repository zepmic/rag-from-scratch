"""Combine ranked result lists from different searches with reciprocal rank fusion."""

from rag_from_scratch.search import ScoredChunk


def reciprocal_rank_fusion(
    rankings: list[list[ScoredChunk]], top_k: int, k: int = 60
) -> list[ScoredChunk]:
    """Merge several ranked lists into one. A chunk scores the sum of 1 / (k + rank) over
    the lists that contain it, with rank starting at 1. Chunks are matched by source and
    position. Returns up to top_k chunks, best first; ties keep the order of first appearance."""
    if k < 0:
        raise ValueError("k must not be negative")
    scores: dict[tuple, float] = {}
    chunks: dict[tuple, ScoredChunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            key = (hit.chunk.source, hit.chunk.position)
            chunks.setdefault(key, hit)
            scores[key] = scores.get(key, 0.0) + 1 / (k + rank)
    order = sorted(scores, key=lambda key: -scores[key])[:top_k]
    return [ScoredChunk(chunk=chunks[key].chunk, score=scores[key]) for key in order]
