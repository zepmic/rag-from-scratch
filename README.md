# rag-from-scratch

A retrieval-augmented generation pipeline whose core is written without a framework or a vector database, with a LangChain version next to it to show which parts a framework takes over and which parts stay manual. Every stage is a small module: loading, chunking, embedding, search, reranking, prompting, evaluation.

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

## Usage

```bash
pip install -e ".[embeddings,llm]"
export ANTHROPIC_API_KEY=...
python -m rag_from_scratch FOLDER "question"
```

This indexes the `.txt`, `.md` and `.pdf` files in `FOLDER` (PDF needs the `pdf` extra), finds chunks with hybrid search and prints the model's answer with the sources it cites. Embeddings are cached in `.rag_cache/`. `--top-k` sets how many chunks the model gets. `--rerank` reorders the hits with a cross-encoder (`rerank` extra), and `--min-score` then answers "not in the documents" without calling the model when no chunk reaches that score. The same steps are available in code as `Pipeline.from_folder(...)` and `ask(question)`.

## LangChain and the own version

The own version does every step by hand: it reads the files, cuts the text into chunks, calls the embedder, keeps the vectors in a numpy matrix and ranks chunks by cosine similarity. Saving and loading the index is also written here. Only numpy is needed for this part.

The LangChain modules (all named `langchain_*`) take over the plumbing:

- Chunking: `RecursiveCharacterTextSplitter` replaces the own chunking. It counts characters, not words, and does not keep the markdown heading of a chunk.
- Storage and search: `InMemoryVectorStore` replaces the numpy matrix and the cosine search.
- Prompt and answer: `ChatPromptTemplate`, a chat model and `StrOutputParser` are joined with `|` into one chain that goes from a question to an answer string.
- Model: `ChatAnthropic` is created by `anthropic_model()`, so the chain does not need to know which provider it talks to.

Two things still come from the own code in the LangChain version: loading the documents, and the embedder, which a small adapter (`LangChainEmbeddings`) hands to LangChain. The own code never imports LangChain, so the core runs without the `langchain` extra.

## Status

Work in progress. Built stage by stage, each stage with tests, and the measuring comes before any claim that one setup is better than another.

So far: loading documents from a folder, chunking their text into overlapping word-based chunks or by paragraph and sentence, each chunk keeping its source file, its position in the document, and the markdown heading of the section it came from. Chunks can be turned into vectors through an embedder; a hash-based embedder with no model stands in for tests, and a sentence-transformers embedder caches each text's vector on disk so it is not re-encoded on a later run. The vectors are kept in a numpy matrix, and the closest chunks to a query are found by cosine similarity. An index can be saved to disk and loaded again. A LangChain retriever does the same job using the same embedder. `python -m rag_from_scratch.langchain_compare FOLDER "question"` shows how many source files the two agree on. BM25 keyword search is written by hand too, with its own tokenizer, idf and the parameters k1 and b. Reciprocal rank fusion merges the BM25 ranking and the vector ranking into one list, and `HybridRetriever` puts both searches behind a single `search(query, top_k)` call. `rerank` reorders those hits with a cross-encoder, which reads the question and a chunk together; `CrossEncoderReranker` needs the `rerank` extra, and the tests use a fake in its place. `maximal_marginal_relevance` picks from a list of hits one at a time and penalizes a chunk that is close to one already picked, so repeated text is less likely to fill all the places. It compares the embedder's vectors, and `lambda_mult` sets the balance between matching the query and being different. `build_prompt` turns a question and a list of hits into one prompt: the hits become numbered sources with their file name and heading, and the model is told to answer only from them, cite them by number, and say "not in the documents" when the answer is not there. `AnthropicLLM` sends such a prompt to a model through `complete(prompt)` and returns the answer text; it needs the `llm` extra and an API key in `ANTHROPIC_API_KEY`, and the tests use a fake client in its place. `check_citations` reads the numbers such as `[1]` or `[1, 2]` from an answer and maps each to the hit it was numbered from; numbers that match no source are listed as unknown. It does not check whether the chunk supports the statement. `answer` puts the prompt and the model together: when no hit reaches `min_score`, it returns "not in the documents" without calling the model. The threshold has no default because it depends on where the scores come from. It fits cosine similarities or cross-encoder scores, but not the fused scores of `HybridRetriever`, which only reflect ranks, so hybrid hits need to go through `rerank` first. No threshold has been measured yet. An LCEL chain puts the retrieved text and the question into a prompt for a chat model; the tests use a fake model, and `anthropic_model()` builds a `ChatAnthropic` model for it when the `langchain` extra is installed.

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q
```
