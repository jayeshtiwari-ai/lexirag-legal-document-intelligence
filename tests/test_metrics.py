# Unit tests for eval/metrics.py.
# Verifies text normalization, evidence matching rules, first-hit rank lookup, Hit Rate, and MRR.

import pytest

from eval.metrics import chunk_has_evidence, first_hit_rank, hit_rate, mrr, normalize_text


def test_normalize_text():
    """Verify normalize_text lowercases, collapses whitespace runs, and strips ends."""
    assert normalize_text("  Hello\n\t  WORLD   2023  ") == "hello world 2023"


def test_chunk_has_evidence():
    """Verify source matching, case/spacing insensitivity, and mismatch rejection."""
    question = {
        "source_file": "act.txt",
        "evidence": "filed within sixty days of the order",
    }
    matching = {"source": "act.txt", "text": "An appeal may be FILED   within\nSixty Days of the order."}
    wrong_source = {"source": "other.txt", "text": "filed within sixty days of the order"}
    missing_text = {"source": "act.txt", "text": "completely unrelated clause"}

    assert chunk_has_evidence(matching, question) is True
    assert chunk_has_evidence(wrong_source, question) is False
    assert chunk_has_evidence(missing_text, question) is False


def test_first_hit_rank():
    """Verify first_hit_rank returns 1-based rank of first match or None."""
    question = {"source_file": "act.txt", "evidence": "verifiable consent of the parent"}
    results = [
        {"source": "act.txt", "text": "unrelated section"},
        {"source": "act.txt", "text": "must obtain Verifiable Consent of the Parent first"},
        {"source": "act.txt", "text": "verifiable consent of the parent again"},
    ]
    assert first_hit_rank(results, question) == 2
    assert first_hit_rank([{"source": "other.txt", "text": "verifiable consent of the parent"}], question) is None


def test_hit_rate_and_mrr_hand_calculated():
    """Verify hit_rate at k=2 and mrr at k=3 against hand-calculated values."""
    ranks = [1, 3, None, 2]
    assert hit_rate(ranks, k=2) == pytest.approx(0.5)
    assert mrr(ranks, k=3) == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)
