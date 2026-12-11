# Unit tests for build_prompt in src/generator.py.
# Tests prompt formatting and citation instructions purely offline with no network or LLM calls.

from src.generator import build_prompt


def test_build_prompt_contains_question_sources_and_fallback_instruction():
    """Verify build_prompt includes the question, every source file, and the fallback sentence."""
    question = "What is the appeal filing window?"
    results = [
        {"id": "1", "source": "a2023-22.txt", "score": 0.9, "text": "Appeal filed within sixty days."},
        {"id": "2", "source": "it_act_2000_updated.txt", "score": 0.7, "text": "High Court appeal within sixty days."},
    ]

    prompt = build_prompt(question, results)

    assert question in prompt
    assert "[a2023-22.txt] Appeal filed within sixty days." in prompt
    assert "[it_act_2000_updated.txt] High Court appeal within sixty days." in prompt
    assert "I could not find this in the documents." in prompt
