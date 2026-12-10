from rag_from_scratch.langchain_compare import main


def test_both_sides_agree_on_a_clear_question(tmp_path, capsys):
    (tmp_path / "fruit.md").write_text("red apples grow on trees", encoding="utf-8")
    (tmp_path / "boats.md").write_text("blue boats sail on water", encoding="utf-8")

    main(str(tmp_path), ["red apples"], top_k=1)

    assert capsys.readouterr().out == "1.00  red apples\n"
