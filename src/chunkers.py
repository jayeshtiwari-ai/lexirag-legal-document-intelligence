# Splits document text into chunks using either fixed-size windows or semantic similarity.
# Both chunkers output identical 4-key dicts so downstream indexers work the same for every method.

import re
import numpy as np

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, SEMANTIC_MAX_CHARS
from src.config import SEMANTIC_MIN_CHARS, SEMANTIC_THRESHOLD
from src.embedder import embed


def simple_chunk(text, source, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split text into overlapping character windows without altering the raw slice text."""
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}.")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}.")
    if overlap >= size:
        raise ValueError(f"overlap ({overlap}) must be smaller than size ({size}).")
    if not text or not text.strip():
        raise ValueError(f"Cannot chunk empty text for source '{source}'.")

    chunks = []
    step = size - overlap
    start = 0

    while start < len(text):
        piece = text[start : start + size]
        # Skip whitespace-only windows without stripping real content from valid chunks.
        if piece.strip():
            chunks.append({
                "id": f"{source}::simple::{len(chunks)}",
                "text": piece,
                "source": source,
                "method": "simple",
            })
        # Stop once the current window reaches the end of the text.
        if start + size >= len(text):
            break
        start += step

    return chunks


def split_sentences(text):
    """Split text on sentence endings or blank lines and drop empty pieces."""
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [part.strip() for part in parts if part.strip()]


def cosine(a, b):
    """Return the dot product of two normalized vectors using numpy."""
    # Normalized embeddings have unit length, so dot product equals cosine similarity.
    return float(np.dot(a, b))


def semantic_chunk(text, source, embed_fn=embed, threshold=SEMANTIC_THRESHOLD,
                   min_chars=SEMANTIC_MIN_CHARS, max_chars=SEMANTIC_MAX_CHARS):
    """Group consecutive sentences into chunks based on similarity and size bounds."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}.")
    if not text or not text.strip():
        raise ValueError(f"Cannot chunk empty text for source '{source}'.")

    # 1. Split into sentences and cut any sentence longer than max_chars into pieces.
    sentences = []
    for sentence in split_sentences(text):
        if len(sentence) <= max_chars:
            sentences.append(sentence)
        else:
            for i in range(0, len(sentence), max_chars):
                piece = sentence[i : i + max_chars].strip()
                if piece:
                    sentences.append(piece)
    if not sentences:
        raise ValueError(f"Cannot chunk empty text for source '{source}'.")

    # 2. Embed all sentences in ONE batch call for the whole document.
    vectors = embed_fn(sentences)

    # 3. Start the first chunk with the first sentence.
    current = [sentences[0]]
    current_len = len(sentences[0])
    chunks = []

    # 4. Walk remaining sentences and split if chunk exceeds max_chars or topic changes.
    for idx in range(1, len(sentences)):
        sentence = sentences[idx]
        sim = cosine(vectors[idx - 1], vectors[idx])
        # Account for the single space added when joining sentences in a chunk.
        too_big = current_len + 1 + len(sentence) > max_chars
        topic_changed = sim < threshold and current_len >= min_chars

        if too_big or topic_changed:
            chunks.append({
                "id": f"{source}::semantic::{len(chunks)}",
                "text": " ".join(current),
                "source": source,
                "method": "semantic",
            })
            current = [sentence]
            current_len = len(sentence)
        else:
            current.append(sentence)
            current_len += 1 + len(sentence)

    # 5. Save the last chunk by joining its sentences with a single space.
    chunks.append({
        "id": f"{source}::semantic::{len(chunks)}",
        "text": " ".join(current),
        "source": source,
        "method": "semantic",
    })
    return chunks


def chunk_documents(docs, method):
    """Chunk all documents using 'simple' or 'semantic' and fail on unknown methods."""
    valid_methods = ["simple", "semantic"]
    if method not in valid_methods:
        raise ValueError(f"Unknown chunking method '{method}'. Valid methods: {valid_methods}")
    if not docs:
        raise ValueError("Cannot chunk an empty document list.")

    chunk_fn = simple_chunk if method == "simple" else semantic_chunk
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_fn(doc["text"], doc["source"]))
    return all_chunks
