"""One retriever that combines BM25 keyword search and vector search."""

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.embeddings import Embedder
from rag_from_scratch.fusion import reciprocal_rank_fusion
from rag_from_scratch.keyword_search import BM25Index
from rag_from_scratch.search import ScoredChunk, VectorIndex


class HybridRetriever:
    """Answers a text query by running BM25 and vector search and fusing both rankings."""

    def __init__(self, keyword_index: BM25Index, vector_index: VectorIndex, embedder: Embedder):
        self.keyword_index = keyword_index
        self.vector_index = vector_index
        self.embedder = embedder

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "HybridRetriever":
        """Build both indexes over the same chunks."""
        return cls(BM25Index(chunks), VectorIndex.build(chunks, embedder), embedder)

    def search(self, query: str, top_k: int, candidates: int | None = None) -> list[ScoredChunk]:
        """Return up to top_k chunks, best first, with reciprocal rank fusion scores.
        Each search contributes its top `candidates` chunks (default: top_k)."""
        pool = top_k if candidates is None else candidates
        keyword_hits = self.keyword_index.search(query, pool)
        query_vector = self.embedder.embed([query])[0]
        vector_hits = self.vector_index.search(query_vector, pool)
        return reciprocal_rank_fusion([keyword_hits, vector_hits], top_k)
