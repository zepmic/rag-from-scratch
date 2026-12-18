"""Rank chunks against a query with BM25, a keyword score built from term counts."""

import math
import re
from collections import Counter

import numpy as np

from rag_from_scratch.chunking import Chunk
from rag_from_scratch.search import ScoredChunk

TOKEN_PATTERN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into runs of letters and digits."""
    return TOKEN_PATTERN.findall(text.lower())


class BM25Index:
    """Scores chunks against a query with BM25, using the parameters k1 and b."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if k1 < 0:
            raise ValueError("k1 must not be negative")
        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self.lengths = np.array([sum(counts.values()) for counts in self.term_counts], dtype=float)
        self.average_length = float(self.lengths.mean()) if len(chunks) else 0.0
        document_frequency = Counter(term for counts in self.term_counts for term in counts)
        self.idf = {term: self._idf(count) for term, count in document_frequency.items()}

    def _idf(self, document_frequency: int) -> float:
        """Inverse document frequency, kept above zero for terms found in most chunks."""
        total = len(self.chunks)
        return math.log(1 + (total - document_frequency + 0.5) / (document_frequency + 0.5))

    def score(self, query: str) -> np.ndarray:
        """BM25 score of every chunk for query."""
        scores = np.zeros(len(self.chunks))
        if self.average_length == 0:
            return scores
        norms = self.k1 * (1 - self.b + self.b * self.lengths / self.average_length)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            counts = np.array([c[term] for c in self.term_counts], dtype=float)
            denominator = counts + norms
            part = np.divide(counts * (self.k1 + 1), denominator, out=np.zeros(len(counts)), where=denominator != 0)
            scores += idf * part
        return scores

    def search(self, query: str, top_k: int) -> list[ScoredChunk]:
        """Return up to top_k chunks with the highest BM25 score, best first.
        Chunks that share no term with the query are left out."""
        scores = self.score(query)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [ScoredChunk(chunk=self.chunks[i], score=float(scores[i])) for i in order if scores[i] > 0]
