"""Map the source numbers cited in an answer back to the retrieved chunks."""

import re
from dataclasses import dataclass

from rag_from_scratch.search import ScoredChunk

CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class Citations:
    """The source numbers of an answer, split by whether such a source exists."""

    cited: dict[int, ScoredChunk]
    unknown: list[int]


def cited_numbers(answer: str) -> list[int]:
    """The numbers cited like [1] or [1, 2], each once, in order of first appearance."""
    numbers = [
        int(number)
        for group in CITATION_PATTERN.findall(answer)
        for number in group.split(",")
    ]
    return list(dict.fromkeys(numbers))


def check_citations(answer: str, hits: list[ScoredChunk]) -> Citations:
    """Match each cited number to its hit. The hits must be the ones, in the same
    order, that the prompt was built from. Numbers without a source end up in unknown."""
    cited = {}
    unknown = []
    for number in cited_numbers(answer):
        if 1 <= number <= len(hits):
            cited[number] = hits[number - 1]
        else:
            unknown.append(number)
    return Citations(cited=cited, unknown=unknown)
