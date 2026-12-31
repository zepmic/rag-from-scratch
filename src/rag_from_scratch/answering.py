"""Answer a question from retrieved chunks, or abstain when none of them is a good match."""

from rag_from_scratch.llm import LLM
from rag_from_scratch.prompting import NOT_IN_DOCUMENTS, build_prompt
from rag_from_scratch.search import ScoredChunk


def answer(question: str, hits: list[ScoredChunk], llm: LLM, min_score: float) -> str:
    """The model's answer to the prompt built from all hits. If no hit scores at least
    min_score, return NOT_IN_DOCUMENTS without calling the model. The scores must measure
    how well a chunk matches, such as cosine similarity or a reranker score. Reciprocal
    rank fusion scores only reflect ranks and do not work here."""
    if not any(hit.score >= min_score for hit in hits):
        return NOT_IN_DOCUMENTS
    return llm.complete(build_prompt(question, hits))
