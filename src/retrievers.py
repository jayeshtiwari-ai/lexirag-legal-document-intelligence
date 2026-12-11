# Implements dense, BM25 keyword, Reciprocal Rank Fusion, and hybrid retrieval functions.
# Every retriever in the project returns the exact same result dictionary shape defined below.

# Result dict contract returned by every retriever:
# {
#     "id": str,      # unique chunk identifier
#     "text": str,    # chunk text content
#     "source": str,  # source document filename
#     "score": float, # similarity/relevance score (higher is better)
# }

import re
from rank_bm25 import BM25Okapi

from src.config import CANDIDATES, RRF_K
from src.embedder import embed


def dense_search(query, collection, k):
    """Search a ChromaDB collection by embedding similarity and return top-k result dicts."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    total = collection.count()
    if total == 0:
        raise ValueError("Cannot search an empty collection.")

    query_vector = embed([query])[0]
    raw = collection.query(
        query_embeddings=[query_vector],
        n_results=min(k, total),
        include=["documents", "metadatas", "distances"],
    )

    results = []
    for chunk_id, text, meta, dist in zip(
        raw["ids"][0], raw["documents"][0], raw["metadatas"][0], raw["distances"][0]
    ):
        # ChromaDB returns cosine distance (0 = identical), so 1 - dist gives similarity.
        results.append({
            "id": chunk_id,
            "text": text,
            "source": meta["source"],
            "score": round(1.0 - float(dist), 4),
        })

    results.sort(key=lambda item: item["score"], reverse=True)
    return results


def tokenize(text):
    """Lowercase text and extract alphanumeric word tokens for BM25 matching."""
    # Skip stop-word removal to keep tokenization simple and preserve short legal words like "no" or "not".
    return re.findall(r"\w+", text.lower())


def build_bm25(chunks):
    """Build and return a BM25Okapi index from chunk['text'] for every chunk."""
    if not chunks:
        raise ValueError("Cannot build BM25 index from an empty chunk list.")
    tokenized_corpus = [tokenize(chunk["text"]) for chunk in chunks]
    return BM25Okapi(tokenized_corpus)


def bm25_search(query, bm25, chunks, k):
    """Return top-k keyword matches from `chunks` (must match build_bm25 order and list)."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    if not chunks:
        raise ValueError("Cannot search an empty chunk list.")

    scores = bm25.get_scores(tokenize(query))
    if len(scores) != len(chunks):
        raise ValueError("chunks length does not match the BM25 index.")

    ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
    results = []
    for idx, raw_score in ranked:
        score = float(raw_score)
        if score <= 0:
            continue
        chunk = chunks[idx]
        results.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "source": chunk["source"],
            "score": round(score, 4),
        })
        if len(results) == k:
            break
    return results


def rrf_merge(result_lists, k):
    """Combine multiple ranked result lists using Reciprocal Rank Fusion and return top-k."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    # BM25 scores and cosine similarities live on incompatible numerical scales,
    # so comparing raw scores directly is unreliable; RRF combines each item's
    # rank positions (1 / (RRF_K + rank)) instead, rewarding consensus across lists.
    scores_by_id = {}
    items_by_id = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            chunk_id = item["id"]
            scores_by_id[chunk_id] = scores_by_id.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
            if chunk_id not in items_by_id:
                items_by_id[chunk_id] = item

    ranked = sorted(scores_by_id.items(), key=lambda pair: pair[1], reverse=True)
    merged = []
    for chunk_id, rrf_score in ranked[:k]:
        item = items_by_id[chunk_id]
        merged.append({
            "id": item["id"],
            "text": item["text"],
            "source": item["source"],
            "score": round(rrf_score, 6),
        })
    return merged


def hybrid_search(query, collection, bm25, chunks, k):
    """Combine dense and BM25 candidate rankings with RRF and return top-k results."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    # Both `collection` and `bm25` must have been built from the exact same `chunks` list.
    dense_hits = dense_search(query, collection, CANDIDATES)
    bm25_hits = bm25_search(query, bm25, chunks, CANDIDATES)
    return rrf_merge([dense_hits, bm25_hits], k)
