# Unit tests for helper functions in mcp_server/server.py.
# Verifies result formatting and run_search input validation without loading any ML models.

from mcp_server import server
from mcp_server.server import format_results, run_search


def test_import_does_not_load_pipeline():
    """Verify importing server.py keeps _pipeline unloaded at import time."""
    assert server._pipeline is None


def test_format_results_shapes_ranked_blocks():
    """Verify format_results outputs rank header, text line, and '---' separators."""
    sample = [
        {"id": "1", "source": "a2023-22.txt", "score": 0.9123, "text": "First legal chunk."},
        {"id": "2", "source": "BNS2023.txt", "score": 0.8011, "text": "Second legal chunk."},
    ]
    formatted = format_results(sample)
    expected = (
        "[1] source=a2023-22.txt score=0.9123\nFirst legal chunk.\n"
        "---\n"
        "[2] source=BNS2023.txt score=0.8011\nSecond legal chunk."
    )
    assert formatted == expected
    assert format_results([]) == "No matching chunks found."


def test_run_search_rejects_empty_query():
    """Verify run_search returns a helpful message for blank queries without loading models."""
    message = run_search("   ", method="rerank", k=5)
    assert "non-empty" in message.lower()


def test_run_search_rejects_unknown_method():
    """Verify run_search lists all valid retrieval methods when given an unknown method."""
    message = run_search("What is consent?", method="invalid", k=5)
    for valid in ["simple", "semantic", "hybrid", "rerank"]:
        assert valid in message
