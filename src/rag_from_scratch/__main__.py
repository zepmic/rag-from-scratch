"""Ask a question about the documents in a folder.

Usage: python -m rag_from_scratch FOLDER "question"
"""

import argparse

from rag_from_scratch.embeddings import Embedder, SentenceTransformerEmbedder
from rag_from_scratch.llm import LLM, AnthropicLLM
from rag_from_scratch.pipeline import Answer, Pipeline
from rag_from_scratch.reranking import CrossEncoderReranker, Reranker

CACHE_DIR = ".rag_cache"


def format_answer(result: Answer) -> str:
    """The answer text, followed by the cited sources and any unknown numbers."""
    lines = [result.text]
    if result.citations.cited:
        lines.append("")
    for number, hit in sorted(result.citations.cited.items()):
        heading = f", {hit.chunk.heading}" if hit.chunk.heading else ""
        lines.append(f"[{number}] {hit.chunk.source.name}{heading}")
    if result.citations.unknown:
        numbers = ", ".join(str(number) for number in result.citations.unknown)
        lines.append(f"\ncited numbers without a source: {numbers}")
    return "\n".join(lines)


def main(
    argv: list[str] | None = None,
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    reranker: Reranker | None = None,
) -> None:
    """Parse the arguments, index the folder and print the answer. The models can be
    passed in to replace the default ones."""
    parser = argparse.ArgumentParser(
        prog="python -m rag_from_scratch",
        description="Ask a question about the documents in a folder.",
    )
    parser.add_argument("folder", help="folder with .txt, .md or .pdf files")
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=5, help="chunks given to the model (default: 5)")
    parser.add_argument("--rerank", action="store_true", help="reorder hits with a cross-encoder")
    parser.add_argument(
        "--min-score",
        type=float,
        help="with --rerank, do not call the model if no chunk reaches this score",
    )
    args = parser.parse_args(argv)

    try:
        pipeline = Pipeline.from_folder(
            args.folder,
            embedder or SentenceTransformerEmbedder(cache_dir=CACHE_DIR),
            llm or AnthropicLLM(),
            top_k=args.top_k,
            reranker=(reranker or CrossEncoderReranker()) if args.rerank else None,
            min_score=args.min_score,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(format_answer(pipeline.ask(args.question)))


if __name__ == "__main__":
    main()
