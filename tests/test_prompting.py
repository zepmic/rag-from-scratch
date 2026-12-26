from pathlib import Path

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.prompting import RULES, build_prompt, format_sources
from rag_from_scratch.search import ScoredChunk


def _hit(name: str, text: str, heading: str | None = None) -> ScoredChunk:
    chunk = Chunk(source=Path("docs") / name, text=text, position=0, heading=heading)
    return ScoredChunk(chunk=chunk, score=0.5)


def test_sources_are_numbered_in_the_given_order():
    hits = [_hit("lamps.md", "The lamp is green.", "Colors"), _hit("doors.txt", "The door is red.")]

    assert format_sources(hits) == (
        "[1] lamps.md, Colors\nThe lamp is green.\n\n[2] doors.txt\nThe door is red."
    )


def test_prompt_holds_rules_sources_and_question():
    prompt = build_prompt("What color is the door?", [_hit("doors.txt", "The door is red.")])

    assert prompt == (
        f"{RULES}\n\nSources:\n\n[1] doors.txt\nThe door is red.\n\n"
        "Question: What color is the door?"
    )


def test_prompt_without_hits_says_there_are_no_sources():
    prompt = build_prompt("What color is the door?", [])

    assert "Sources:\n\n(none)\n\n" in prompt


def test_braces_in_text_are_kept_as_they_are():
    prompt = build_prompt("What is {x}?", [_hit("notes.txt", "Write {x} here.")])

    assert "Write {x} here." in prompt
    assert prompt.endswith("Question: What is {x}?")
