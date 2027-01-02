import numpy as np
import pytest

from rag_from_scratch.embeddings import HashEmbedder
from rag_from_scratch.pipeline import Pipeline
from rag_from_scratch.prompting import NOT_IN_DOCUMENTS


class FakeLLM:
    def __init__(self, reply: str = "on trees [1]"):
        self.reply = reply
        self.prompts = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


class WordReranker:
    """Scores 1 for texts that contain the word, 0 for the rest."""

    def __init__(self, word: str):
        self.word = word

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        return np.array([float(self.word in text) for text in texts])


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "fruit.md").write_text("# Apples\nred apples grow on trees", encoding="utf-8")
    (tmp_path / "boats.md").write_text("blue boats sail on water", encoding="utf-8")
    return tmp_path


def test_ask_sends_the_best_chunk_and_maps_the_citation(folder):
    llm = FakeLLM()
    pipeline = Pipeline.from_folder(folder, HashEmbedder(), llm, top_k=1)

    result = pipeline.ask("where do red apples grow?")

    assert result.text == "on trees [1]"
    assert result.citations.cited[1].chunk.source.name == "fruit.md"
    assert "red apples grow" in llm.prompts[0]
    assert "blue boats" not in llm.prompts[0]


def test_reranker_chooses_among_more_than_top_k_chunks(folder):
    pipeline = Pipeline.from_folder(
        folder, HashEmbedder(), FakeLLM(), top_k=1, reranker=WordReranker("boats")
    )

    result = pipeline.ask("red apples")

    assert result.citations.cited[1].chunk.source.name == "boats.md"


def test_ask_abstains_below_min_score_without_calling_the_model(folder):
    llm = FakeLLM()
    pipeline = Pipeline.from_folder(
        folder, HashEmbedder(), llm, reranker=WordReranker("trains"), min_score=0.5
    )

    assert pipeline.ask("red apples").text == NOT_IN_DOCUMENTS
    assert llm.prompts == []


def test_min_score_without_reranker_is_rejected(folder):
    with pytest.raises(ValueError, match="reranker"):
        Pipeline.from_folder(folder, HashEmbedder(), FakeLLM(), min_score=0.5)


def test_top_k_must_be_positive(folder):
    with pytest.raises(ValueError, match="top_k"):
        Pipeline.from_folder(folder, HashEmbedder(), FakeLLM(), top_k=0)


def test_folder_without_text_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no text"):
        Pipeline.from_folder(tmp_path, HashEmbedder(), FakeLLM())
