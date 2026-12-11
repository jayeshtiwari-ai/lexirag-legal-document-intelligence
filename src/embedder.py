# Loads the sentence-transformer model once and turns text lists into normalized embedding vectors.
# Caching the model at module level avoids reloading weights on every query or document batch.

from sentence_transformers import SentenceTransformer

from src.config import EMBED_MODEL

# Module-level cache so the embedding model loads from disk only once per process.
_model = None


def get_model():
    """Return the cached SentenceTransformer model, loading it on first call."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def embed(texts):
    """Convert a list of strings into a list of normalized float embedding vectors."""
    if not texts:
        return []
    model = get_model()
    vectors = model.encode(
        list(texts),
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    # Convert numpy rows to plain Python lists of floats for downstream compatibility.
    return vectors.tolist()
