"""Ask the own index and the LangChain retriever the same questions.

Usage: python -m rag_from_scratch.langchain_compare FOLDER "question" ["question" ...]

The two cut documents differently, so hits are compared by source file.
"""

import sys

from langchain_core.retrievers import BaseRetriever

from rag_from_scratch.chunking import chunk_documents
from rag_from_scratch.embeddings import Embedder, HashEmbedder
from rag_from_scratch.langchain_retriever import build_retriever
from rag_from_scratch.loading import load_documents
from rag_from_scratch.search import VectorIndex


def source_overlap(
    question: str, index: VectorIndex, embedder: Embedder, retriever: BaseRetriever, top_k: int
) -> float:
    """Shared source files divided by all source files either side returned."""
    own = {str(hit.chunk.source) for hit in index.search(embedder.embed([question])[0], top_k)}
    other = {hit.metadata["source"] for hit in retriever.invoke(question)}
    union = own | other
    return len(own & other) / len(union) if union else 1.0


def main(folder: str, questions: list[str], top_k: int = 3) -> None:
    documents = load_documents(folder)
    # shortcut: HashEmbedder only matches words, use SentenceTransformerEmbedder for real documents
    embedder = HashEmbedder(dimensions=512)
    index = VectorIndex.build(chunk_documents(documents, chunk_size=80, overlap=10), embedder)
    retriever = build_retriever(documents, embedder, top_k=top_k)
    for question in questions:
        print(f"{source_overlap(question, index, embedder, retriever, top_k):.2f}  {question}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
