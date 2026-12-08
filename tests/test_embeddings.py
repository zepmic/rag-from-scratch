import numpy as np
import pytest

from rag_from_scratch.embeddings import HashEmbedder, SentenceTransformerEmbedder


def test_embed_returns_one_row_per_text():
    vectors = HashEmbedder(dimensions=16).embed(["fees are due", "custody in London", "redemption"])

    assert vectors.shape == (3, 16)


def test_embed_is_deterministic_across_instances():
    text = "redemption needs ten units minimum"

    first = HashEmbedder(dimensions=32).embed([text])
    second = HashEmbedder(dimensions=32).embed([text])

    assert np.array_equal(first, second)


def test_embed_gives_same_vector_for_same_text():
    vectors = HashEmbedder(dimensions=32).embed(["fees are due monthly", "fees are due monthly"])

    assert np.array_equal(vectors[0], vectors[1])


def test_embed_normalizes_vectors_to_unit_length():
    vectors = HashEmbedder(dimensions=32).embed(["fees are due monthly", "custody is in London"])

    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_embed_empty_text_gives_zero_vector():
    vectors = HashEmbedder(dimensions=16).embed([""])

    assert np.array_equal(vectors[0], np.zeros(16))


def test_embed_shared_words_are_closer_than_unrelated_text():
    embedder = HashEmbedder(dimensions=64)
    vectors = embedder.embed(
        [
            "fees are due every month without exception",
            "fees are due every month, no exceptions apply",
            "redemption needs ten units of gold",
        ]
    )

    similar = np.dot(vectors[0], vectors[1])
    unrelated = np.dot(vectors[0], vectors[2])

    assert similar > unrelated


def _fake_encoder():
    """Stand-in for a sentence-transformers model: one call per batch, two numbers per text."""
    calls = []

    def encode_fn(texts: list[str]) -> np.ndarray:
        calls.append(list(texts))
        return np.array([[len(text), text.count(" ")] for text in texts])

    encode_fn.calls = calls
    return encode_fn


def test_sentence_transformer_embedder_returns_one_row_per_text(tmp_path):
    embedder = SentenceTransformerEmbedder(cache_dir=tmp_path, encode_fn=_fake_encoder())

    vectors = embedder.embed(["redemption needs ten units", "fees are due monthly"])

    assert vectors.shape == (2, 2)


def test_sentence_transformer_embedder_caches_on_disk(tmp_path):
    encode_fn = _fake_encoder()
    first = SentenceTransformerEmbedder(cache_dir=tmp_path, encode_fn=encode_fn)
    first.embed(["redemption needs ten units"])

    assert any(tmp_path.glob("*.npy"))

    second = SentenceTransformerEmbedder(cache_dir=tmp_path, encode_fn=encode_fn)
    second.embed(["redemption needs ten units"])

    assert len(encode_fn.calls) == 1


def test_sentence_transformer_embedder_only_encodes_missing_texts(tmp_path):
    encode_fn = _fake_encoder()
    embedder = SentenceTransformerEmbedder(cache_dir=tmp_path, encode_fn=encode_fn)
    embedder.embed(["redemption needs ten units"])

    embedder.embed(["redemption needs ten units", "fees are due monthly"])

    assert encode_fn.calls == [["redemption needs ten units"], ["fees are due monthly"]]


def test_sentence_transformer_embedder_without_cache_dir_always_encodes():
    encode_fn = _fake_encoder()
    embedder = SentenceTransformerEmbedder(cache_dir=None, encode_fn=encode_fn)

    embedder.embed(["redemption needs ten units"])
    embedder.embed(["redemption needs ten units"])

    assert len(encode_fn.calls) == 2


def test_sentence_transformer_embedder_imports_sentence_transformers_lazily():
    embedder = SentenceTransformerEmbedder(cache_dir=None)

    with pytest.raises(ModuleNotFoundError):
        embedder.embed(["redemption needs ten units"])
