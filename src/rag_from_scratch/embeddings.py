"""Turn text into vectors, with a model-free stand-in for use in tests."""

import hashlib
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    """Something that turns a batch of texts into a matrix of vectors, one row per text."""

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """Deterministic, model-free embedder for tests: hashes each word into one of a
    fixed number of buckets and counts it there, so texts sharing words end up close."""

    def __init__(self, dimensions: int = 64):
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimensions))
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, _word_bucket(word, self.dimensions)] += 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms != 0)


def _word_bucket(word: str, dimensions: int) -> int:
    """Map a word to a stable bucket index, independent of Python's hash randomization."""
    digest = hashlib.md5(word.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % dimensions
