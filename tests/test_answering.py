from pathlib import Path

from rag_from_scratch.answering import answer
from rag_from_scratch.chunking import Chunk
from rag_from_scratch.prompting import NOT_IN_DOCUMENTS, build_prompt
from rag_from_scratch.search import ScoredChunk


class FakeLLM:
    """Records each prompt and returns a fixed answer."""

    def __init__(self):
        self.prompts = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "The door is red [1]."


def _hits(*scores: float) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk=Chunk(source=Path("notes.txt"), text=f"text {i}", position=i), score=score)
        for i, score in enumerate(scores)
    ]


def test_weak_hits_give_no_answer_and_skip_the_model():
    llm = FakeLLM()

    assert answer("door?", _hits(0.1, 0.2), llm, min_score=0.5) == NOT_IN_DOCUMENTS
    assert llm.prompts == []


def test_no_hits_give_no_answer():
    llm = FakeLLM()

    assert answer("door?", [], llm, min_score=0.0) == NOT_IN_DOCUMENTS
    assert llm.prompts == []


def test_one_strong_hit_is_enough_and_all_hits_stay_in_the_prompt():
    llm = FakeLLM()
    hits = _hits(0.1, 0.8)

    assert answer("door?", hits, llm, min_score=0.5) == "The door is red [1]."
    assert llm.prompts == [build_prompt("door?", hits)]


def test_a_score_equal_to_the_threshold_is_enough():
    llm = FakeLLM()

    answer("door?", _hits(0.5), llm, min_score=0.5)

    assert len(llm.prompts) == 1


def test_negative_thresholds_work_for_reranker_scores():
    llm = FakeLLM()

    assert answer("door?", _hits(-8.0), llm, min_score=-2.0) == NOT_IN_DOCUMENTS
    answer("door?", _hits(-1.0), llm, min_score=-2.0)

    assert len(llm.prompts) == 1
