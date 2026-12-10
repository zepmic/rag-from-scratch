from pathlib import Path

from rag_from_scratch.embeddings import HashEmbedder
from rag_from_scratch.langchain_retriever import build_retriever
from rag_from_scratch.loading import Document


def test_retriever_returns_the_matching_document_first():
    documents = [
        Document(path=Path("fruit.md"), text="red apples grow on trees"),
        Document(path=Path("boats.md"), text="blue boats sail on water"),
    ]
    retriever = build_retriever(documents, HashEmbedder(), top_k=1)

    hits = retriever.invoke("red apples")

    assert [hit.metadata["source"] for hit in hits] == ["fruit.md"]
