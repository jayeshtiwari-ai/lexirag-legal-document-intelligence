# Integration test for ChromaDB indexing and dense_search using the real embedding model.
# Verifies end-to-end persistence, semantic ranking, and the standard result dict schema.

from src.indexer import build_index, get_client, get_collection
from src.retrievers import dense_search


def test_dense_search_ranks_matching_topic_first(tmp_path):
    """Index 3 topic chunks with real embeddings and verify a cricket query ranks cricket first."""
    chunks = [
        {
            "id": "cooking.txt::simple::0",
            "text": "Simmer tomatoes with garlic, olive oil, and fresh basil for a pasta sauce.",
            "source": "cooking.txt",
            "method": "simple",
        },
        {
            "id": "cricket.txt::simple::0",
            "text": "In cricket, the bowler delivers the ball toward the batsman guarding the wicket.",
            "source": "cricket.txt",
            "method": "simple",
        },
        {
            "id": "space.txt::simple::0",
            "text": "Mars orbits the Sun and has polar ice caps beneath a thin carbon dioxide atmosphere.",
            "source": "space.txt",
            "method": "simple",
        },
    ]

    client = get_client(tmp_path)
    build_index(chunks, "test_topics", client=client)
    collection = get_collection("test_topics", client=client)

    results = dense_search("How does a bowler take a wicket in cricket?", collection, k=3)

    assert len(results) == 3
    assert results[0]["id"] == "cricket.txt::simple::0"
    assert results[0]["source"] == "cricket.txt"

    expected_keys = {"id", "text", "source", "score"}
    for item in results:
        assert set(item.keys()) == expected_keys
        assert isinstance(item["score"], float)

    assert results[0]["score"] >= results[1]["score"] >= results[2]["score"]
