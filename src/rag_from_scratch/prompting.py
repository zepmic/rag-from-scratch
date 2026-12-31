"""Build the prompt for a language model from a question and the retrieved chunks."""

from rag_from_scratch.search import ScoredChunk

NOT_IN_DOCUMENTS = "not in the documents"

RULES = (
    "Answer the question using only the numbered sources below, not your own knowledge. "
    "After each statement, cite the sources it comes from by their number, like [1]. "
    f'If the sources do not contain the answer, say "{NOT_IN_DOCUMENTS}".'
)


def format_sources(hits: list[ScoredChunk]) -> str:
    """Number the hits from 1 in the given order, each with its file name and,
    if it has one, its section heading."""
    blocks = []
    for number, hit in enumerate(hits, start=1):
        label = hit.chunk.source.name
        if hit.chunk.heading:
            label += f", {hit.chunk.heading}"
        blocks.append(f"[{number}] {label}\n{hit.chunk.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, hits: list[ScoredChunk]) -> str:
    """The rules, then the sources, then the question, as one string."""
    sources = format_sources(hits) or "(none)"
    return f"{RULES}\n\nSources:\n\n{sources}\n\nQuestion: {question}"
