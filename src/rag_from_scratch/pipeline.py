"""Index a folder of documents and answer questions about them."""

from dataclasses import dataclass
from pathlib import Path

from rag_from_scratch.answering import answer
from rag_from_scratch.chunking import chunk_documents
from rag_from_scratch.citations import Citations, check_citations
from rag_from_scratch.embeddings import Embedder
from rag_from_scratch.hybrid import HybridRetriever
from rag_from_scratch.llm import LLM
from rag_from_scratch.loading import load_documents
from rag_from_scratch.reranking import Reranker, rerank

CANDIDATES = 20


@dataclass
class Answer:
    """The answer text and the sources it cites."""

    text: str
    citations: Citations


class Pipeline:
    """Retrieves chunks with hybrid search, optionally reranks them and asks the model.
    min_score is compared with the reranker's scores, so it needs a reranker."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm: LLM,
        top_k: int = 5,
        reranker: Reranker | None = None,
        min_score: float | None = None,
    ):
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if min_score is not None and reranker is None:
            raise ValueError("min_score needs a reranker")
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.reranker = reranker
        self.min_score = min_score

    @classmethod
    def from_folder(
        cls,
        folder: str | Path,
        embedder: Embedder,
        llm: LLM,
        top_k: int = 5,
        reranker: Reranker | None = None,
        min_score: float | None = None,
        chunk_size: int = 150,
        overlap: int = 30,
    ) -> "Pipeline":
        """Load, chunk and index the documents in folder."""
        chunks = chunk_documents(load_documents(folder), chunk_size, overlap)
        if not chunks:
            raise ValueError(f"no text found in {folder}")
        retriever = HybridRetriever.build(chunks, embedder)
        return cls(retriever, llm, top_k=top_k, reranker=reranker, min_score=min_score)

    def ask(self, question: str) -> Answer:
        """Answer question from the indexed documents."""
        candidates = max(CANDIDATES, self.top_k)
        if self.reranker is None:
            hits = self.retriever.search(question, self.top_k, candidates)
        else:
            hits = self.retriever.search(question, candidates)
            hits = rerank(question, hits, self.reranker, self.top_k)
        min_score = float("-inf") if self.min_score is None else self.min_score
        text = answer(question, hits, self.llm, min_score)
        return Answer(text=text, citations=check_citations(text, hits))
