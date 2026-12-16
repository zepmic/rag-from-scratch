import sys
from pathlib import Path

import pytest

from langchain_core.language_models import FakeListChatModel

from rag_from_scratch.embeddings import HashEmbedder
from rag_from_scratch.langchain_chain import anthropic_model, build_chain
from rag_from_scratch.langchain_retriever import build_retriever
from rag_from_scratch.loading import Document


class RecordingModel(FakeListChatModel):
    seen: list = []

    def _call(self, messages, *args, **kwargs):
        self.seen.extend(messages)
        return super()._call(messages, *args, **kwargs)


def test_chain_puts_retrieved_text_and_question_into_the_prompt():
    documents = [Document(path=Path("fruit.md"), text="red apples grow on trees")]
    model = RecordingModel(responses=["on trees"])
    chain = build_chain(build_retriever(documents, HashEmbedder()), model)

    answer = chain.invoke("where do apples grow?")

    system, question = model.seen
    assert answer == "on trees"
    assert "[fruit.md]\nred apples grow on trees" in system.content
    assert question.content == "where do apples grow?"


def test_anthropic_model_reports_a_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_anthropic", None)

    with pytest.raises(ImportError):
        anthropic_model()
