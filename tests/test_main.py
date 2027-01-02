import pytest

from rag_from_scratch.__main__ import main
from rag_from_scratch.embeddings import HashEmbedder


class FakeLLM:
    def __init__(self, reply: str):
        self.reply = reply

    def complete(self, prompt: str) -> str:
        return self.reply


def test_prints_the_answer_with_its_sources(tmp_path, capsys):
    (tmp_path / "fruit.md").write_text("# Apples\nred apples grow on trees", encoding="utf-8")

    main([str(tmp_path), "red apples"], embedder=HashEmbedder(), llm=FakeLLM("on trees [1] [7]"))

    assert capsys.readouterr().out == (
        "on trees [1] [7]\n\n[1] fruit.md, Apples\n\ncited numbers without a source: 7\n"
    )


def test_missing_folder_exits_with_a_message(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([str(tmp_path / "nowhere"), "red apples"], embedder=HashEmbedder(), llm=FakeLLM(""))

    assert exit_info.value.code == 2
    assert "not a folder" in capsys.readouterr().err
