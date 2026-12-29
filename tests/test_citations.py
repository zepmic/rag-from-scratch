from pathlib import Path

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.citations import check_citations, cited_numbers
from rag_from_scratch.search import ScoredChunk


def _hit(text: str) -> ScoredChunk:
    chunk = Chunk(source=Path("docs") / "notes.txt", text=text, position=0)
    return ScoredChunk(chunk=chunk, score=0.5)


def test_numbers_are_listed_once_in_order_of_first_appearance():
    answer = "The door is red [2]. The lamp is green [1][2]."

    assert cited_numbers(answer) == [2, 1]


def test_several_numbers_in_one_bracket_are_read():
    assert cited_numbers("Both are painted [1, 3] [2,4].") == [1, 3, 2, 4]


def test_other_brackets_are_not_citations():
    assert cited_numbers("A list [a], a gap [ ], a note [see 1] and x[i].") == []


def test_cited_numbers_are_matched_to_hits_counting_from_one():
    hits = [_hit("The door is red."), _hit("The lamp is green."), _hit("The rug is blue.")]

    result = check_citations("Blue rug [3], red door [1].", hits)

    assert result.cited == {3: hits[2], 1: hits[0]}
    assert result.unknown == []


def test_numbers_without_a_source_are_reported_as_unknown():
    hits = [_hit("The door is red.")]

    result = check_citations("Red [1], green [2], blue [0].", hits)

    assert result.cited == {1: hits[0]}
    assert result.unknown == [2, 0]


def test_answer_without_citations_has_nothing_to_match():
    result = check_citations("not in the documents", [_hit("The door is red.")])

    assert result.cited == {}
    assert result.unknown == []
