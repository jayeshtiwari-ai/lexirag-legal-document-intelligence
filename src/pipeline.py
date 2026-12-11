# Connects document loading, chunking, vector/BM25 indexing, retrieval, and reranking.
# Caches chunk data with a config fingerprint so repeat runs skip re-embedding unchanged docs.

import argparse
import json

from src.chunkers import chunk_documents
from src.config import (
    ADVANCED_CHUNKING, CANDIDATES, CHROMA_FOLDER, CHUNK_OVERLAP, CHUNK_SIZE,
    EMBED_MODEL, METHODS, SEMANTIC_MAX_CHARS, SEMANTIC_MIN_CHARS, SEMANTIC_THRESHOLD, TOP_K,
)
from src.indexer import build_index, get_client, get_collection
from src.loader import load_documents
from src.reranker import rerank
from src.retrievers import build_bm25, dense_search, hybrid_search


def _compute_fingerprint(docs):
    """Build a JSON-serializable fingerprint of document sizes, chunk settings, and model."""
    return {
        "docs": [{"source": doc["source"], "length": len(doc["text"])} for doc in docs],
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "semantic_threshold": SEMANTIC_THRESHOLD,
        "semantic_min_chars": SEMANTIC_MIN_CHARS,
        "semantic_max_chars": SEMANTIC_MAX_CHARS,
        "embed_model": EMBED_MODEL,
    }


def _try_load_cache(cache_path, fingerprint, client):
    """Return cached chunks and collections if the fingerprint and Chroma collections match."""
    if not cache_path.exists():
        return None, None
    cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
    if cache_data.get("fingerprint") != fingerprint or "chunks" not in cache_data:
        return None, None

    existing = {col.name for col in client.list_collections()}
    if "simple_chunks" not in existing or "semantic_chunks" not in existing:
        return None, None

    collections = {
        "simple": get_collection("simple_chunks", client=client),
        "semantic": get_collection("semantic_chunks", client=client),
    }
    return cache_data["chunks"], collections


def build_pipeline(rebuild=False):
    """Load or rebuild chunk indexes and return the pipeline state dictionary."""
    docs = load_documents()
    fingerprint = _compute_fingerprint(docs)
    client = get_client()
    cache_path = CHROMA_FOLDER / "chunks_cache.json"

    chunks_by_method, collections = (None, None) if rebuild else _try_load_cache(cache_path, fingerprint, client)
    if chunks_by_method is None:
        simple_chunks = chunk_documents(docs, "simple")
        semantic_chunks = chunk_documents(docs, "semantic")
        chunks_by_method = {"simple": simple_chunks, "semantic": semantic_chunks}
        collections = {
            "simple": build_index(simple_chunks, "simple_chunks", client=client),
            "semantic": build_index(semantic_chunks, "semantic_chunks", client=client),
        }
        CHROMA_FOLDER.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"fingerprint": fingerprint, "chunks": chunks_by_method}), encoding="utf-8")

    # BM25 lives in memory and is always built from the configured advanced chunking set.
    bm25 = build_bm25(chunks_by_method[ADVANCED_CHUNKING])
    return {"chunks": chunks_by_method, "collections": collections, "bm25": bm25}


def retrieve(pipeline, method, query, k=TOP_K):
    """Run one of the benchmark retrieval methods and return top-k result dicts."""
    if method not in METHODS:
        raise ValueError(f"Unknown retrieval method '{method}'. Valid methods: {METHODS}")

    if method == "simple":
        return dense_search(query, pipeline["collections"]["simple"], k)
    if method == "semantic":
        return dense_search(query, pipeline["collections"]["semantic"], k)

    adv_col = pipeline["collections"][ADVANCED_CHUNKING]
    adv_chunks = pipeline["chunks"][ADVANCED_CHUNKING]
    if method == "hybrid":
        return hybrid_search(query, adv_col, pipeline["bm25"], adv_chunks, k)

    # Rerank fetches a wider candidate pool with hybrid search, then scores pairs with CrossEncoder.
    candidates = hybrid_search(query, adv_col, pipeline["bm25"], adv_chunks, CANDIDATES)
    return rerank(query, candidates, k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build RAG indexes or query all 4 retrieval methods.")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild all chunks and Chroma collections.")
    parser.add_argument("--query", type=str, help="Run a query across all 4 retrieval methods.")
    args = parser.parse_args()

    if not args.rebuild and not args.query:
        parser.print_help()
    else:
        pipe = build_pipeline(rebuild=args.rebuild)
        if args.rebuild:
            for name in ["simple", "semantic"]:
                items = pipe["chunks"][name]
                avg_len = sum(len(c["text"]) for c in items) / len(items)
                print(f"{name}: {len(items)} chunks, avg length {avg_len:.1f} chars")
        if args.query:
            for method in METHODS:
                print(f"\n=== Method: {method} ===")
                hits = retrieve(pipe, method, args.query, k=3)
                for rank, hit in enumerate(hits, start=1):
                    snippet = hit["text"][:150].replace("\n", " ")
                    print(f"[{rank}] {hit['source']} (score={hit['score']}): {snippet}")
