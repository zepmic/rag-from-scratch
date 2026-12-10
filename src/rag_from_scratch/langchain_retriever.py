"""The same retrieval step built with LangChain, to compare with the own index."""

from langchain_core.documents import Document as LangChainDocument
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore, VectorStoreRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_from_scratch.embeddings import Embedder
from rag_from_scratch.loading import Document


class LangChainEmbeddings(Embeddings):
    """Lets LangChain use one of the embedders from this package."""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.embed(texts).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_retriever(
    documents: list[Document],
    embedder: Embedder,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    top_k: int = 3,
) -> VectorStoreRetriever:
    """Split the documents and index them in memory. Unlike the own chunking,
    chunk_size and chunk_overlap count characters, not words."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(
        [LangChainDocument(page_content=d.text, metadata={"source": str(d.path)}) for d in documents]
    )
    store = InMemoryVectorStore(LangChainEmbeddings(embedder))
    store.add_documents(chunks)
    return store.as_retriever(search_kwargs={"k": top_k})
