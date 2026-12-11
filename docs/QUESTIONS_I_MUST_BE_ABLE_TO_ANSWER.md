# 25 Tricky Interview Questions About LexiRAG (Code-Specific)

1. **Why does `src/pipeline.py` store `chunks_cache.json` inside `CHROMA_FOLDER` and rebuild if document lengths change?**
   `_compute_fingerprint()` hashes document names/lengths, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `SEMANTIC_*`, and `EMBED_MODEL`. If any change (or either Chroma collection is missing), `_try_load_cache()` returns `None` so stale embeddings are never served; otherwise startup skips re-embedding.

2. **Why does `src/chunkers.py` have `current_len + 1 + len(sentence) > max_chars` instead of `+ len(sentence)`?**
   Because `semantic_chunk()` joins sentences in `current` with a single `" "` (`" ".join(current)`). Without that `+ 1` for the space, two strings totaling `800` chars would produce an `801`-char chunk and fail the `<= SEMANTIC_MAX_CHARS` invariant.

3. **Why does `semantic_chunk()` accept `embed_fn=embed` as a parameter?**
   It is dependency injection without classes or mocking frameworks: `tests/test_chunkers.py` passes `fake_embed` (returning `[1, 0]` or `[0, 1]`) so semantic boundary tests run deterministically in milliseconds without loading `all-MiniLM-L6-v2`.

4. **Why does `semantic_chunk()` embed all sentences in one call (`embed_fn(sentences)`) instead of inside the loop?**
   Calling `SentenceTransformer.encode()` once batches sentences (`batch_size=32`) on vectorized matrix ops, which is dramatically faster than thousands of single-sentence Python-to-PyTorch calls.

5. **Why does `simple_chunk()` break when `start + size >= len(text)`?**
   Once `start + size >= len(text)`, the slice already reaches the end of the document. Continuing another `size - overlap` step would emit a tiny tail slice shorter than `overlap`, breaking the invariant tested in `test_consecutive_chunks_overlap_exact`.

6. **In `src/indexer.py`, why does `build_index()` call `delete_collection()` before `create_collection()`, and how does it set cosine distance?**
   Deleting an existing collection guarantees rebuilt chunks never mix with old IDs from deleted/edited docs. In ChromaDB `1.5.9`, distance is set via `configuration={"hnsw": {"space": "cosine"}}` at creation time.

7. **Why does `src/retrievers.py` convert Chroma distances via `1.0 - float(dist)`?**
   ChromaDB's cosine HNSW index returns *distance* (`0.0` = identical, `2.0` = opposite). Subtracting from `1.0` converts it to cosine *similarity* so higher `score` means better match—matching BM25, RRF, and CrossEncoder conventions.

8. **Why does `tokenize()` in `src/retrievers.py` skip stop-word removal?**
   `re.findall(r"\w+", text.lower())` is simple to explain and preserves short legal words like `"no"`, `"not"`, `"or"`, and section numbers that standard stop-word lists strip out.

9. **What breaks silently if `chunks` passed to `bm25_search()` differs from `build_bm25(chunks)`?**
   `BM25Okapi.get_scores()` returns a score array indexed purely by integer position `0..N-1`. If `chunks` is in a different order or comes from `simple` instead of `ADVANCED_CHUNKING` (`semantic`), `chunks[idx]` returns the wrong text—which `bm25_search()` partially guards with a length check and `src/pipeline.py` prevents by storing `chunks[ADVANCED_CHUNKING]`.

10. **Why does `rrf_merge()` round to 6 decimals while `dense_search()` and `bm25_search()` round to 4?**
    With `RRF_K = 60`, `1 / (60 + rank)` values are small (`~0.016393` at rank 1, `~0.016129` at rank 2). Rounding to 4 decimals would collapse adjacent ranks into ties, whereas 6 decimals preserves rank distinctions cleanly.

11. **What happens in `hybrid_search()` if `bm25_search()` returns `[]` (no keyword overlap)?**
    `bm25_search()` skips zero-score chunks and returns `[]`. `rrf_merge([dense_hits, []], k)` handles empty sublists gracefully and falls back to ranking the `dense_hits` cleanly by `1 / (60 + rank)`.

12. **Why does `src/reranker.py` copy each candidate dict (`dict(item)`) instead of mutating `item["score"] = ...`?**
   Mutating dictionaries in place would corrupt scores if a caller reused candidate lists across experiments or comparisons. Copying keeps `rerank()` side-effect free.

13. **Why does `src/pipeline.py` allow `print()` at the bottom but nowhere else in `src/`?**
   Library modules imported by `mcp_server/server.py` share `stdout` with the MCP JSON-RPC protocol. A stray `print()` inside `retrieve()` or `build_pipeline()` would corrupt JSON-RPC framing and break Claude Desktop; putting CLI printing strictly under `if __name__ == "__main__":` prevents that.

14. **Why does `mcp_server/server.py` import `MCPServer` from `mcp.server.mcpserver` instead of `FastMCP`?**
   In the installed `mcp` `2.3.0` (v2 SDK), `FastMCP` was deprecated/removed and renamed to `MCPServer` (discovered via Rule 11 by inspecting the installed package).

15. **Why does `mcp_server/server.py` clamp `k` (`max(1, min(10, int(k)))`) and lazy-load `_pipeline` inside `get_pipeline()`?**
   Clamping prevents an LLM client from requesting `k=0` (which raises `ValueError` in `dense_search`) or `k=1000`. Lazy loading ensures MCP server startup and `list_documents` respond instantly without waiting ~15s to load PyTorch models.

16. **Why does `eval/run_eval.py` run one unmeasured warm-up `retrieve()` call in `evaluate_method()`?**
   The very first call to `dense_search` or `rerank` lazy-loads `SentenceTransformer` or `CrossEncoder` weights into memory (`get_model()`, `get_reranker()`). Measuring that cold start would distort average per-query latency for the first question.

17. **Why does `eval/run_eval.py` use `build_pipeline(rebuild=True)` while `app/streamlit_app.py` and `mcp_server/server.py` use `rebuild=False`?**
   `eval/run_eval.py` is the source-of-truth benchmark and CI gate, so it always rebuilds from `data/docs/` to ensure zero stale cache artifacts. Streamlit and MCP prioritize fast startup when `chunks_cache.json` is valid.

18. **Why does `app/streamlit_app.py` add `Path(__file__).resolve().parent.parent` to `sys.path`?**
   Running `streamlit run app/streamlit_app.py` puts `app/` on `sys.path`, not the repository root, so `from src.pipeline import build_pipeline` and `from app.tabs import ...` would raise `ModuleNotFoundError` without adding `PROJECT_ROOT`.

19. **In `app/tabs.py`, Tab 2 displays top 3 results per method, so why does `_render_compare_column()` call `retrieve(..., k=TOP_K)` (`k=5`)?**
   The banner at the top of each column reports `"HIT at rank N"` or `"MISS in top 5"`, matching `eval/run_eval.py`'s `Hit@5` definition. Fetching `TOP_K=5` makes the banner exact while slicing `hits[:3]` keeps the 4-column UI readable.

20. **Why does `app/streamlit_app.py` use `@st.cache_resource(show_spinner=False)` instead of `@st.cache_data`?**
   `build_pipeline()` returns non-serializable live objects (ChromaDB `Collection` handles and `BM25Okapi` index). `@st.cache_data` pickles return values, whereas `@st.cache_resource` caches shared singleton objects across reruns.

21. **How does `tests/test_questions.py` guarantee no silent typo in `data/questions.json` can skew the benchmark?**
   `test_question_sources_and_evidence_exist()` verifies every `source_file` exists in `data/docs/`, every `evidence` string is `>= 25` chars, and `normalize_text(evidence)` appears in the normalized document text—including the exact `id` in every failure message.

22. **Why did `check_gate()` in `eval/run_eval.py` pass at `0.78` when `MIN_HIT_RATE` is `0.73` and `MAX_ALLOWED_DROP` is `0.04`?**
   `check_gate()` enforces two checks on `GATED_METHOD = "rerank"`: `0.78 >= 0.73` (`MIN_HIT_RATE`) and `0.78 >= 0.78 - 0.04 = 0.74` (`baseline.json` floor). Notice the baseline floor (`0.74`) is actually stricter than `0.73` until `MIN_HIT_RATE` is raised.

23. **Why did `tests/test_generator.py` test only `build_prompt()` and not `generate_answer()`?**
   Keeping LLM calls out of `pytest` and CI avoids flaky network failures, API key secrets in GitHub Actions, and rate-limit quota errors while still verifying prompt rules and `[source]` formatting.

24. **Why does `scripts/prepare_docs.py` normalize `(\w)-\n[ \t]*(\w)` before splitting paragraphs?**
   PDFs wrap long words with hyphens at line ends (`infor-\nmation`). Rejoining hyphenated word breaks *before* turning single `\n` into spaces prevents `"infor- mation"` from breaking both BM25 tokenization and semantic embeddings.

25. **Why does `.github/workflows/eval.yml` install CPU PyTorch before `pip install -r requirements.txt`?**
   On Linux CI runners, `sentence-transformers` pulls `torch`, whose default PyPI wheel bundles massive NVIDIA CUDA libraries. Installing from `https://download.pytorch.org/whl/cpu` first satisfies `torch` with a lightweight CPU build and saves minutes of CI install time.
