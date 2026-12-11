# Unit tests for tokenize, bm25_search, and rrf_merge in src/retrievers.py.
# Verifies keyword tokenization, zero-score filtering, and exact Reciprocal Rank Fusion math.

from src.config import RRF_K
from src.retrievers import bm25_search, build_bm25, rrf_merge, tokenize


def test_tokenize_handles_punctuation_and_capitals():
    """Verify tokenize lowercases text and strips punctuation into word tokens."""
    tokens = tokenize("Section 12(A): Right to Privacy, Act 2023!")
    assert tokens == ["section", "12", "a", "right", "to", "privacy", "act", "2023"]


def test_bm25_search_matches_and_skips_zero_scores():
    """Verify BM25 ranks a unique-keyword match first and returns [] on no match."""
    chunks = [
        {"id": "c1", "text": "Apple pie recipe with sugar", "source": "a.txt", "method": "simple"},
        {"id": "c2", "text": "Cricket bowler takes a wicket", "source": "b.txt", "method": "simple"},
        {"id": "c3", "text": "Mars planet orbits the sun", "source": "c.txt", "method": "simple"},
        {"id": "c4", "text": "Contract agreement signed today", "source": "d.txt", "method": "simple"},
    ]
    bm25 = build_bm25(chunks)

    hits = bm25_search("wicket", bm25, chunks, k=3)
    assert len(hits) == 1
    assert hits[0]["id"] == "c2"
    assert set(hits[0].keys()) == {"id", "text", "source", "score"}
    assert hits[0]["score"] > 0

    no_hits = bm25_search("quantum", bm25, chunks, k=3)
    assert no_hits == []


def test_rrf_merge_prefers_consensus_and_computes_exact_score():
    """Verify RRF ranks items in both lists highest and matches exact RRF_K=60 formula."""
    list_one = [
        {"id": "only_one", "text": "First in list one", "source": "a.txt", "score": 0.9},
        {"id": "shared", "text": "Second in list one", "source": "b.txt", "score": 0.8},
    ]
    list_two = [
        {"id": "shared", "text": "Second in list one", "source": "b.txt", "score": 5.0},
        {"id": "only_two", "text": "Second in list two", "source": "c.txt", "score": 4.0},
    ]

    merged = rrf_merge([list_one, list_two], k=3)
    assert [item["id"] for item in merged] == ["shared", "only_one", "only_two"]

    expected_shared_score = round(1.0 / (RRF_K + 2) + 1.0 / (RRF_K + 1), 6)
    assert merged[0]["score"] == expected_shared_score
    assert set(merged[0].keys()) == {"id", "text", "source", "score"}
