# Manages ChromaDB vector collections for indexing and loading embedded document chunks.
# Isolating database setup here keeps storage details out of chunkers and retrievers.

import chromadb
from chromadb.errors import NotFoundError

from src.config import CHROMA_FOLDER
from src.embedder import embed


def get_client(path=CHROMA_FOLDER):
    """Return a persistent ChromaDB client stored at the given directory path."""
    return chromadb.PersistentClient(path=str(path))


def build_index(chunks, name, client=None):
    """Rebuild a cosine-distance ChromaDB collection from chunk dicts and return it."""
    if not chunks:
        raise ValueError("Cannot build index from an empty chunk list.")
    if client is None:
        client = get_client()

    # Delete any existing collection with this name so rebuilds never mix stale chunks.
    existing_names = [col.name for col in client.list_collections()]
    if name in existing_names:
        client.delete_collection(name=name)

    # ChromaDB 1.5+ configures the distance metric via HNSW configuration at creation time.
    collection = client.create_collection(
        name=name,
        configuration={"hnsw": {"space": "cosine"}},
    )

    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk["text"] for chunk in batch]
        vectors = embed(texts)
        collection.add(
            ids=[chunk["id"] for chunk in batch],
            documents=texts,
            embeddings=vectors,
            metadatas=[{"source": chunk["source"]} for chunk in batch],
        )

    return collection


def get_collection(name, client=None):
    """Return an existing ChromaDB collection or fail loudly if it has not been built."""
    if client is None:
        client = get_client()
    try:
        return client.get_collection(name=name)
    except NotFoundError as exc:
        raise ValueError(
            f"Collection '{name}' does not exist. Build the index first."
        ) from exc
