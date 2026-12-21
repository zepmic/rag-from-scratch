from pathlib import Path

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.embeddings import HashEmbedder
from rag_from_scratch.hybrid import HybridRetriever


def _chunks(*texts: str) -> list[Chunk]:
    return [Chunk(source=Path("doc.md"), text=text, position=i) for i, text in enumerate(texts)]


def test_finds_chunk_matching_the_query():
    chunks = _chunks("apples grow on trees", "boats float on water", "cats sleep all day")
    retriever = HybridRetriever.build(chunks, HashEmbedder())

    results = retriever.search("boats on water", top_k=1)

    assert results[0].chunk.position == 1


def test_respects_top_k():
    chunks = _chunks("one fish", "two fish", "red fish", "blue fish")
    retriever = HybridRetriever.build(chunks, HashEmbedder())

    assert len(retriever.search("fish", top_k=2)) == 2


def test_keyword_only_match_is_still_returned():
    chunks = _chunks("alpha beta", "gamma delta")
    retriever = HybridRetriever.build(chunks, HashEmbedder(dimensions=1))

    results = retriever.search("delta", top_k=2)

    assert results[0].chunk.position == 1


def test_more_candidates_widen_the_pool():
    chunks = _chunks("fish one", "fish two", "fish three")
    retriever = HybridRetriever.build(chunks, HashEmbedder())

    assert len(retriever.search("fish", top_k=3, candidates=1)) < 3
    assert len(retriever.search("fish", top_k=3, candidates=3)) == 3
