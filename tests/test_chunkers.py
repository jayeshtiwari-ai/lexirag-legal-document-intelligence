# Unit tests for simple_chunk, semantic_chunk, and chunk_documents in src/chunkers.py.
# Uses a fake embed function for semantic tests so unit tests run fast without loading ML weights.

import pytest

from src.chunkers import chunk_documents, semantic_chunk, simple_chunk

SAMPLE_TEXT = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 10


def fake_embed(sentences):
    """Return [1, 0] when a sentence contains 'cat' and [0, 1] otherwise."""
    return [[1.0, 0.0] if "cat" in sentence else [0.0, 1.0] for sentence in sentences]


def test_no_chunk_longer_than_size():
    """Verify every simple chunk is at most `size` characters long."""
    size = 40
    chunks = simple_chunk(SAMPLE_TEXT, "sample.txt", size=size, overlap=10)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk["text"]) <= size


def test_consecutive_chunks_overlap_exact():
    """Verify consecutive simple chunks overlap by exactly `overlap` characters."""
    overlap = 12
    chunks = simple_chunk(SAMPLE_TEXT, "sample.txt", size=50, overlap=overlap)
    assert len(chunks) > 2
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        assert prev_chunk["text"][-overlap:] == next_chunk["text"][:overlap]


def test_chunk_ids_are_unique():
    """Verify every generated simple chunk has a unique sequential ID."""
    chunks = simple_chunk(SAMPLE_TEXT, "sample.txt", size=60, overlap=15)
    ids = [chunk["id"] for chunk in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "sample.txt::simple::0"


def test_chunk_dict_has_exact_four_keys():
    """Verify each simple chunk dictionary contains the exact 4 expected keys."""
    chunks = simple_chunk(SAMPLE_TEXT, "sample.txt", size=80, overlap=20)
    expected_keys = {"id", "text", "source", "method"}
    for chunk in chunks:
        assert set(chunk.keys()) == expected_keys
        assert chunk["source"] == "sample.txt"
        assert chunk["method"] == "simple"


def test_overlap_greater_or_equal_size_raises_value_error():
    """Verify overlap >= size fails loudly with ValueError."""
    with pytest.raises(ValueError):
        simple_chunk(SAMPLE_TEXT, "sample.txt", size=50, overlap=50)
    with pytest.raises(ValueError):
        simple_chunk(SAMPLE_TEXT, "sample.txt", size=50, overlap=60)


def test_semantic_topic_change_creates_new_chunk():
    """Verify semantic_chunk splits when topic vectors diverge and min_chars is met."""
    text = "The cat slept. Another cat played. Legal contracts bind parties. Clauses govern terms."
    chunks = semantic_chunk(text, "doc.txt", embed_fn=fake_embed, threshold=0.5, min_chars=1, max_chars=200)
    assert len(chunks) == 2
    assert "cat" in chunks[0]["text"]
    assert "cat" not in chunks[1]["text"]


def test_semantic_no_chunk_exceeds_max_chars():
    """Verify semantic_chunk caps every chunk at max_chars, even for long sentences."""
    long_sentence = "A" * 95 + "."
    text = f"{long_sentence} Short cat sentence. Another short cat sentence."
    max_chars = 40
    chunks = semantic_chunk(text, "doc.txt", embed_fn=fake_embed, min_chars=1, max_chars=max_chars)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk["text"]) <= max_chars


def test_semantic_ids_are_unique():
    """Verify semantic chunks have unique IDs and the standard 4-key structure."""
    text = "Cat one. Legal two. Cat three."
    chunks = semantic_chunk(text, "doc.txt", embed_fn=fake_embed, min_chars=1, max_chars=200)
    ids = [chunk["id"] for chunk in chunks]
    assert len(ids) == len(set(ids))
    assert ids[0] == "doc.txt::semantic::0"
    for chunk in chunks:
        assert set(chunk.keys()) == {"id", "text", "source", "method"}
        assert chunk["method"] == "semantic"


def test_chunk_documents_rejects_unknown_method():
    """Verify chunk_documents raises ValueError listing valid methods for unknown input."""
    docs = [{"source": "doc.txt", "text": "Some sample text."}]
    with pytest.raises(ValueError, match="simple.*semantic"):
        chunk_documents(docs, "unknown")
