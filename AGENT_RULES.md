# LexiRAG – Project Rules

## PROJECT

**"LexiRAG – Hybrid RAG-Based Legal Document Intelligence and Retrieval Benchmark"** — a benchmark that compares 4 retrieval strategies for RAG on 50 questions, runs the evaluation in GitHub Actions as a quality gate, shows results in a Streamlit demo and exposes the best retriever as an MCP server. It is a resume project for an AI engineer fresher. Every line of code must be easy to explain in an interview.

## RULES

1. **SIMPLE CODE.** Plain functions and dictionaries. No classes unless unavoidable. No decorators (except where a library requires one: Streamlit cache, MCP tool). No lambdas longer than one line, no clever one-liners, no metaprogramming, no type-hint gymnastics.
2. **NO RAG FRAMEWORKS.** Do not use LangChain, LlamaIndex, Haystack or similar. Allowed libraries: `chromadb`, `sentence-transformers`, `rank-bm25`, `pypdf`, `streamlit`, `mcp`, `pytest`, `numpy`, and the Python standard library. Ask the user before adding anything else.
3. **COMMENTS.** Every file starts with a 2-3 line comment: what it does and why it exists. Every function has a 1-2 line docstring. Put a short comment above any line a beginner would not understand.
4. **SIZE.** Aim for under 120 lines per file, never over 150. If a file grows, split it into small helper functions or a second file.
5. **NO EXTRA FEATURES.** Do only what the current task says. If something extra seems needed, tell the user first instead of adding it.
6. **ONE SOURCE OF TRUTH.** All settings (paths, model names, chunk sizes, thresholds) live in `src/config.py`. Never hard-code them anywhere else.
7. **NO `print()` INSIDE `src/`.** Library code returns values. Printing is allowed only in scripts, `eval/`, `app/` and inside `if __name__ == '__main__':` blocks. (The MCP server breaks if library code prints.)
8. **RELIABILITY.** Fail loudly with clear, human-readable error messages (missing folder, empty documents, unknown method, missing API key). No silent `try`/`except` that hides problems.
9. **NEVER INVENT RESULTS.** Every number in any report or README must come from actually running the code.
10. **CROSS-PLATFORM.** Must work on Windows, Mac and Linux: use `pathlib`, no shell-only tricks.
11. **LIBRARY VERSIONS CHANGE.** If an API call fails, read the documentation or source of the INSTALLED version and use the correct current API. Do not guess.
12. **AFTER EVERY TASK** reply with:
    - (a) the list of files created or changed,
    - (b) a 5-line plain-English explanation of each file so it can be explained in an interview,
    - (c) the exact commands to test it,
    - (d) what should be seen if it works.
    Then STOP and wait for the next task.
