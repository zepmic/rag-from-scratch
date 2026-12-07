import numpy as np

from rag_from_scratch.embeddings import HashEmbedder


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
