# Builds grounded RAG prompts and generates cited answers with the Google Gen AI SDK.
# Optional answer generation sits on top of retrieval without affecting benchmark evaluation.

from google import genai
from google.genai import types

from src.config import LLM_MODEL


def build_prompt(question, results):
    """Format retrieved chunks and the user question into a strict grounded-citation prompt."""
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    context_blocks = [f"[{item['source']}] {item['text']}" for item in results]
    context_text = "\n\n".join(context_blocks)
    return (
        "You answer questions using ONLY the context below.\n"
        "If the answer is not in the context, reply exactly: I could not find this in the documents.\n"
        "After every fact, cite the source file in square brackets, for example [file_name.txt].\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION: {question}"
    )


def generate_answer(question, results, api_key):
    """Call the configured Gemini Flash model at temperature 0 to answer from retrieved chunks."""
    if not api_key or not api_key.strip():
        raise ValueError("Missing Gemini API key. Provide GEMINI_API_KEY to generate an answer.")
    if not results:
        return "I could not find this in the documents."

    prompt = build_prompt(question, results)
    client = genai.Client(api_key=api_key.strip())
    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt,
        # Temperature 0 keeps answers deterministic and grounded in the retrieved chunks.
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return (response.text or "").strip()
