"""Turn text into vectors, with a model-free stand-in for use in tests."""

import hashlib
from pathlib import Path
from typing import Callable, Protocol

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


class SentenceTransformerEmbedder:
    """Embedder backed by a sentence-transformers model, imported lazily so the
    package is only required when this class is actually used. Vectors for a text
    are cached on disk under `cache_dir`, keyed by model name and text, so the model
    does not need to re-encode a text it has already seen."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        cache_dir: str | Path | None = None,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    ):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._encode_fn = encode_fn

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[np.ndarray | None] = [self._read_cache(text) for text in texts]
        missing = [i for i, vector in enumerate(vectors) if vector is None]

        if missing:
            fresh = self._encode([texts[i] for i in missing])
            for i, vector in zip(missing, fresh):
                vector = np.asarray(vector)
                vectors[i] = vector
                self._write_cache(texts[i], vector)

        return np.array(vectors)

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._encode_fn is not None:
            return self._encode_fn(texts)

        import sentence_transformers

        model = sentence_transformers.SentenceTransformer(self.model_name)
        return model.encode(texts)

    def _cache_path(self, text: str) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(f"{self.model_name}\n{text}".encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.npy"

    def _read_cache(self, text: str) -> np.ndarray | None:
        path = self._cache_path(text)
        if path is not None and path.exists():
            return np.load(path)
        return None

    def _write_cache(self, text: str, vector: np.ndarray) -> None:
        path = self._cache_path(text)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vector)
