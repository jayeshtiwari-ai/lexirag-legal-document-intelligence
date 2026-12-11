# Unit tests for src/pipeline.py.
# Verifies that retrieve() rejects unknown retrieval methods without loading heavy ML models.

import pytest

from src.pipeline import retrieve


def test_retrieve_rejects_unknown_method():
    """Verify retrieve() raises ValueError listing valid methods for an unknown method."""
    dummy_pipeline = {"chunks": {}, "collections": {}, "bm25": None}
    with pytest.raises(ValueError, match="simple.*semantic.*hybrid.*rerank"):
        retrieve(dummy_pipeline, "invalid_method", "What is the penalty?")
