# rag-from-scratch

A retrieval-augmented generation pipeline whose core is written without a framework or a vector database, with a LangChain version next to it for comparison. Every stage is a small module: loading, chunking, embedding, search, reranking, prompting, evaluation.

## The problem

My other project, [a study of tokenized gold](https://github.com/zepmic/crypto_analytics) (XAUT, PAXG) against spot gold, shows days where the tokens trade away from the gold price. Why the gap does not close right away depends on things written in long documents: redemption minimums, fees, custody terms, attestation reports, and the rules that apply in the EU. Reading all of that for every question is slow, and a language model that answers from memory will happily invent a fee or a minimum.

So the question here is: can a retrieval pipeline answer "what does it cost to redeem PAXG for physical gold?" with a quote from the actual document, and say "not in the documents" when the answer is not there?

## Idea

1. Load the documents (terms, whitepapers, attestation reports, regulation text).
2. Cut them into chunks.
3. Turn chunks into vectors and keep them in a numpy matrix.
4. For a question, find the closest chunks, with keyword search and vector search combined.
5. Give the best chunks to a language model with the instruction to answer only from them and cite them.
6. Measure how often the right chunk is found, and how often the answer is grounded.

## Layout

```
src/rag_from_scratch/   source code
tests/                  pytest tests
```

## Status

Work in progress. Built stage by stage, each stage with tests, and the measuring comes before any claim that one setup is better than another.

So far: loading documents from a folder, chunking their text into overlapping word-based chunks or by paragraph and sentence, each chunk keeping its source file, its position in the document, and the markdown heading of the section it came from. Chunks can be turned into vectors through an embedder; a hash-based embedder with no model stands in for tests, and a sentence-transformers embedder caches each text's vector on disk so it is not re-encoded on a later run. The vectors are kept in a numpy matrix, and the closest chunks to a query are found by cosine similarity. An index can be saved to disk and loaded again. A LangChain retriever does the same job using the same embedder. `python -m rag_from_scratch.langchain_compare FOLDER "question"` shows how many source files the two agree on. An LCEL chain puts the retrieved text and the question into a prompt for a chat model; the tests use a fake model, and `anthropic_model()` builds a `ChatAnthropic` model for it when the `langchain` extra is installed.

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q
```
