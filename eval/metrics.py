# Implements retrieval evaluation metrics: text normalization, evidence matching, Hit Rate, and MRR.
# Keeping metric math in one small module ensures tests and benchmark reports use identical formulas.

import re


def normalize_text(text):
    """Lowercase text, collapse whitespace runs to single spaces, and strip ends. Example: 'Hi  There\\n' -> 'hi there'."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def chunk_has_evidence(chunk, question):
    """Return True if chunk matches question source and contains normalized evidence. Example: same source + substring -> True."""
    if chunk["source"] != question["source_file"]:
        return False
    return normalize_text(question["evidence"]) in normalize_text(chunk["text"])


def first_hit_rank(results, question):
    """Return 1-based rank of the first result with evidence, or None if missing. Example: match at index 1 -> 2."""
    for rank, item in enumerate(results, start=1):
        if chunk_has_evidence(item, question):
            return rank
    return None


def hit_rate(ranks, k):
    """Return fraction of questions whose hit rank is at most k. Example: hit_rate([1, 3, None, 2], 2) -> 0.5."""
    if not ranks:
        raise ValueError("ranks cannot be empty.")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    hits = sum(1 for rank in ranks if rank is not None and rank <= k)
    return hits / len(ranks)


def mrr(ranks, k):
    """Return Mean Reciprocal Rank capped at k (0 for misses or ranks > k). Example: mrr([1, 3, None, 2], 3) -> 0.4583."""
    if not ranks:
        raise ValueError("ranks cannot be empty.")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    total = sum(1.0 / rank for rank in ranks if rank is not None and rank <= k)
    return total / len(ranks)
