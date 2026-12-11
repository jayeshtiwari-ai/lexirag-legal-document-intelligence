# Loads the cross-encoder model once and reranks candidate chunks for a query.
# Reranking refines hybrid search candidates by scoring query and chunk text together.

from sentence_transformers import CrossEncoder

from src.config import RERANK_MODEL

# Module-level cache so the cross-encoder weights load only once per process.
_reranker = None


def get_reranker():
    """Return the cached CrossEncoder model, loading it on first call."""
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def rerank(query, candidates, k):
    """Score (query, candidate) pairs with the cross-encoder and return the top-k dicts."""
    if not candidates:
        return []
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    # A bi-encoder (embeddings) reads query and chunk separately; a cross-encoder reads
    # them together, so it is slower but more accurate - that is why we use it only on the top 20.
    pairs = [(query, item["text"]) for item in candidates]
    scores = get_reranker().predict(pairs, show_progress_bar=False)

    reranked = []
    for item, raw_score in zip(candidates, scores):
        updated = dict(item)
        updated["score"] = round(float(raw_score), 4)
        reranked.append(updated)

    reranked.sort(key=lambda item: item["score"], reverse=True)
    return reranked[:k]
