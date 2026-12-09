"""Keep chunk vectors in a numpy matrix and find the closest ones to a query."""

from dataclasses import dataclass

import numpy as np

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.embeddings import Embedder


@dataclass
class ScoredChunk:
    """A chunk together with its cosine similarity to a query."""

    chunk: Chunk
    score: float


class VectorIndex:
    """Holds one vector per chunk and ranks chunks by cosine similarity to a query vector."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        self.chunks = chunks
        self.vectors = vectors

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        """Embed each chunk's text and store the resulting vectors."""
        vectors = embedder.embed([chunk.text for chunk in chunks])
        return cls(chunks, vectors)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[ScoredChunk]:
        """Return up to top_k chunks with the highest cosine similarity to query_vector,
        ordered from most to least similar."""
        scores = _cosine_similarity(self.vectors, query_vector)
        order = np.argsort(-scores)[:top_k]
        return [ScoredChunk(chunk=self.chunks[i], score=float(scores[i])) for i in order]


def _cosine_similarity(vectors: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
    """Cosine similarity between each row of vectors and query_vector, 0 where either is zero."""
    norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query_vector)
    dot = vectors @ query_vector
    return np.divide(dot, norms, out=np.zeros(dot.shape), where=norms != 0)
