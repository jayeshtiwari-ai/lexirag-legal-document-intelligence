# Validation tests for the benchmark answer key in data/questions.json.
# Ensures every question has valid metadata, sufficient length, and verifiable evidence in data/docs/.

import json

from eval.metrics import normalize_text
from src.config import DOCS_FOLDER, MIN_QUESTIONS, QUESTIONS_FILE

REQUIRED_KEYS = {"id", "question", "source_file", "evidence", "type"}


def _load_questions():
    """Read and parse QUESTIONS_FILE as a list of question dicts."""
    assert QUESTIONS_FILE.exists(), f"Missing questions file: {QUESTIONS_FILE}"
    data = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    assert isinstance(data, list), "questions.json must contain a JSON list."
    return data


def test_question_count_and_unique_ids():
    """Verify at least MIN_QUESTIONS exist and all question ids are unique."""
    questions = _load_questions()
    assert len(questions) >= MIN_QUESTIONS, (
        f"Expected at least {MIN_QUESTIONS} questions, found {len(questions)}."
    )

    seen_ids = set()
    duplicates = []
    for index, q in enumerate(questions):
        assert "id" in q, f"Question at index {index} is missing required key 'id'."
        qid = q["id"]
        if qid in seen_ids:
            duplicates.append(f"Question id {qid}: duplicate id found.")
        seen_ids.add(qid)
    assert not duplicates, "\n".join(duplicates)


def test_questions_keys_and_type_balance():
    """Verify required keys, valid question types, and at least 10 direct and 10 paraphrased."""
    questions = _load_questions()
    errors = []
    type_counts = {"direct": 0, "paraphrased": 0}

    for index, q in enumerate(questions):
        qid = q.get("id", f"index={index}")
        missing = sorted(REQUIRED_KEYS - set(q.keys()))
        if missing:
            errors.append(f"Question id {qid}: missing keys {missing}.")
            continue
        qtype = q["type"]
        if qtype not in type_counts:
            errors.append(f"Question id {qid}: invalid type '{qtype}' (expected 'direct' or 'paraphrased').")
        else:
            type_counts[qtype] += 1

    assert not errors, "\n".join(errors)
    assert type_counts["direct"] >= 10, f"Expected at least 10 'direct' questions, found {type_counts['direct']}."
    assert type_counts["paraphrased"] >= 10, (
        f"Expected at least 10 'paraphrased' questions, found {type_counts['paraphrased']}."
    )


def test_question_sources_and_evidence_exist():
    """Verify each source_file exists, evidence >= 25 chars, and evidence appears in source text."""
    questions = _load_questions()
    doc_cache = {}
    errors = []

    for q in questions:
        qid = q["id"]
        source_file = q["source_file"]
        evidence = q["evidence"]
        source_path = DOCS_FOLDER / source_file

        if not source_path.exists():
            errors.append(f"Question id {qid}: source_file '{source_file}' not found in {DOCS_FOLDER}.")
            continue
        if len(evidence) < 25:
            errors.append(f"Question id {qid}: evidence is too short ({len(evidence)} chars, minimum 25).")
            continue

        if source_file not in doc_cache:
            doc_cache[source_file] = normalize_text(source_path.read_text(encoding="utf-8"))
        if normalize_text(evidence) not in doc_cache[source_file]:
            errors.append(f"Question id {qid}: evidence not found in '{source_file}': {evidence!r}")

    assert not errors, "\n".join(errors)
