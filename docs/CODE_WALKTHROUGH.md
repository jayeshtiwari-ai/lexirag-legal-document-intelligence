# LexiRAG Code Walkthrough

This walkthrough explains every source file in `src/`, `eval/`, `scripts/`, `app/`, and `mcp_server/` so you can trace and explain every single function in an interview. *(Note: `src/__init__.py`, `eval/__init__.py`, and `scripts/__init__.py` are empty package marker files.)*

---

## `src/config.py`

**Purpose:** Acts as the single source of truth for every folder path, model identifier, chunking constant, retrieval setting, and CI gate threshold.

- *(No functions — defines module-level constants using `pathlib.Path`.)*
  - **What it sets:** Resolves `PROJECT_ROOT` from `Path(__file__).resolve().parent.parent`, defines `RAW_FOLDER`, `DOCS_FOLDER`, `QUESTIONS_FILE`, `CHROMA_FOLDER`, `RESULTS_FOLDER`, model names (`EMBED_MODEL`, `RERANK_MODEL`, `LLM_MODEL`), chunking parameters (`CHUNK_SIZE=500`, `CHUNK_OVERLAP=50`, `SEMANTIC_THRESHOLD=0.4`, `SEMANTIC_MIN_CHARS=200`, `SEMANTIC_MAX_CHARS=800`), retrieval constants (`TOP_K=5`, `CANDIDATES=20`, `RRF_K=60`, `ADVANCED_CHUNKING="semantic"`, `METHODS`), and CI gate settings (`MIN_QUESTIONS=50`, `GATED_METHOD="rerank"`, `MIN_HIT_RATE=0.73`, `MAX_ALLOWED_DROP=0.04`).
  - **Why it exists:** Prevents hard-coded magic numbers across files and ensures paths work regardless of which directory launches the app or MCP server.

**Interview line:** "Every setting lives in `src/config.py` anchored to `PROJECT_ROOT`, so changing a model or threshold updates the CLI, evaluator, Streamlit app, and MCP server at once."

---

## `src/loader.py`

**Purpose:** Loads cleaned UTF-8 text documents from `data/docs/` into a uniform list of dictionaries.

- **`load_documents()`**
  - **Inputs:** None (reads `DOCS_FOLDER` from `src/config.py`).
  - **Outputs:** List of dicts `[{"source": "<filename>.txt", "text": "<full text>"}, ...]` sorted alphabetically by filename.
  - **Why it exists:** Gives every chunker and tool (`mcp_server/server.py`, `src/pipeline.py`) one consistent, validated document format.
  - **How it works:**
    1. Verifies `DOCS_FOLDER` exists and contains `.txt` files; otherwise raises `FileNotFoundError` telling you to run `python -m scripts.prepare_docs`.
    2. Loops over sorted `.txt` paths, reads each in UTF-8, raises `ValueError` if a file is empty/whitespace, and appends `{"source": path.name, "text": text}`.

**Interview line:** "`load_documents()` enforces sorted, non-empty UTF-8 inputs from `data/docs/` and fails loudly with the exact setup command if the folder hasn't been prepared yet."

---

## `src/embedder.py`

**Purpose:** Lazy-loads the sentence-transformer embedding model once and converts text lists into unit-normalized vectors.

- **`get_model()`**
  - **Inputs:** None.
  - **Outputs:** Cached `SentenceTransformer` instance (`sentence-transformers/all-MiniLM-L6-v2`).
  - **Why it exists:** Loading transformer weights takes seconds; caching in module-level `_model` avoids reloading on every batch or query.
  - **How it works:** Checks `if _model is None:`, instantiates `SentenceTransformer(EMBED_MODEL)`, stores it in `_model`, and returns it.
- **`embed(texts)`**
  - **Inputs:** List or sequence of strings (`texts`).
  - **Outputs:** `list[list[float]]` of L2-normalized 384-dimensional embeddings (`[]` if input is empty).
  - **Why it exists:** Normalizes embeddings at encoding time so cosine similarity reduces to a fast dot product.
  - **How it works:**
    1. Returns `[]` immediately on empty input.
    2. Calls `get_model().encode(list(texts), batch_size=32, show_progress_bar=False, normalize_embeddings=True)` and converts the NumPy array with `.tolist()`.

**Interview line:** "`src/embedder.py` lazy-loads `all-MiniLM-L6-v2` once per process and encodes normalized batches of 32 without progress bars so it stays fast and silent for the MCP server."

---

## `src/chunkers.py`

**Purpose:** Splits documents into uniform 4-key chunk dictionaries (`id`, `text`, `source`, `method`) using either fixed-size windows or semantic sentence grouping.

- **`simple_chunk(text, source, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)`**
  - **Inputs:** Document `text`, `source` filename, window `size` (500), and `overlap` (50).
  - **Outputs:** List of chunk dicts with `method="simple"` and `id="<source>::simple::<n>"`.
  - **Why it exists:** Serves as the naive baseline to quantify how much smarter chunking improves retrieval.
  - **How it works:**
    1. Validates `size > 0`, `overlap >= 0`, `overlap < size`, and non-empty `text`.
    2. Slides `start` by `step = size - overlap`, skips whitespace-only slices without altering raw text, and stops once `start + size >= len(text)`.
- **`split_sentences(text)`**
  - **Inputs:** Document `text`.
  - **Outputs:** List of stripped non-empty sentence strings.
  - **Why it exists:** Breaks text into natural sentence/paragraph units before computing semantic shifts.
  - **How it works:** Splits on `(?<=[.!?])\s+|\n{2,}` with `re.split`, strips each piece, and drops empty strings.
- **`cosine(a, b)`**
  - **Inputs:** Two normalized embedding vectors `a` and `b`.
  - **Outputs:** Python `float` cosine similarity.
  - **Why it exists:** Measures topic continuity between adjacent sentences in `semantic_chunk`.
  - **How it works:** Computes `float(np.dot(a, b))` since normalized vectors have unit length.
- **`semantic_chunk(text, source, embed_fn=embed, threshold=SEMANTIC_THRESHOLD, min_chars=SEMANTIC_MIN_CHARS, max_chars=SEMANTIC_MAX_CHARS)`**
  - **Inputs:** Document `text`, `source`, injectable `embed_fn` (for fast unit tests), similarity `threshold` (`0.4`), and size bounds (`200`–`800`).
  - **Outputs:** List of chunk dicts with `method="semantic"` and `id="<source>::semantic::<n>"`.
  - **Why it exists:** Keeps related sentences together instead of slicing mid-word, while staying under the embedding model's ~1,000-char token window.
  - **How it works:**
    1. Calls `split_sentences(text)` and cuts any single sentence longer than `max_chars` into `max_chars` pieces.
    2. Calls `embed_fn(sentences)` once for the whole document.
    3. Starts `current = [sentences[0]]`, then for each next sentence computes `sim = cosine(vectors[idx - 1], vectors[idx])`.
    4. Splits if `current_len + 1 + len(sentence) > max_chars` (`too_big`) or if `sim < threshold and current_len >= min_chars` (`topic_changed`).
    5. Joins sentences in each group with `" "` and flushes the final group.
- **`chunk_documents(docs, method)`**
  - **Inputs:** List of document dicts `docs`, `method` (`"simple"` or `"semantic"`).
  - **Outputs:** Combined list of chunk dicts across all documents.
  - **Why it exists:** Dispatches chunking uniformly and rejects invalid method names loudly.
  - **How it works:** Validates `method in ["simple", "semantic"]` and non-empty `docs`, then runs the chosen chunker over every doc.

**Interview line:** "Both `simple_chunk` and `semantic_chunk` output the exact same 4-key schema, and `semantic_chunk` embeds all sentences in one batch call while capping length at 800 chars so `MiniLM` never silently truncates the end."

---

## `src/indexer.py`

**Purpose:** Creates, rebuilds, and loads persistent cosine-distance collections in ChromaDB.

- **`get_client(path=CHROMA_FOLDER)`**
  - **Inputs:** Directory path (`CHROMA_FOLDER` by default).
  - **Outputs:** `chromadb.PersistentClient` instance.
  - **Why it exists:** Centralizes database path handling and allows tests to pass pytest's `tmp_path`.
  - **How it works:** Calls `chromadb.PersistentClient(path=str(path))`.
- **`build_index(chunks, name, client=None)`**
  - **Inputs:** List of `chunks`, collection `name`, optional `client`.
  - **Outputs:** Newly populated ChromaDB `Collection`.
  - **Why it exists:** Rebuilds vector collections cleanly without leaving stale vectors from prior runs.
  - **How it works:**
    1. Rejects empty `chunks`, deletes any existing collection matching `name`, and creates a fresh collection with `configuration={"hnsw": {"space": "cosine"}}`.
    2. Loops in batches of 64, embeds `chunk["text"]`, and calls `collection.add(ids=..., documents=..., embeddings=..., metadatas=[{"source": ...}])`.
- **`get_collection(name, client=None)`**
  - **Inputs:** Collection `name`, optional `client`.
  - **Outputs:** Existing ChromaDB `Collection`.
  - **Why it exists:** Gives readers a clear error instead of a cryptic library traceback if indexes haven't been built.
  - **How it works:** Calls `client.get_collection(name=name)` and converts `NotFoundError` into a `ValueError` telling you to build the index first.

**Interview line:** "`src/indexer.py` configures ChromaDB `1.5.9` explicitly for HNSW cosine space, embeds in batches of 64, and deletes stale collections on rebuild so indexes never drift."

---

## `src/retrievers.py`

**Purpose:** Implements dense vector search, BM25 keyword search, Reciprocal Rank Fusion (RRF), and hybrid search, all returning the standard 4-key result dict (`id`, `text`, `source`, `score`).

- **`dense_search(query, collection, k)`**
  - **Inputs:** `query` string, Chroma `collection`, result count `k`.
  - **Outputs:** Top `k` result dicts sorted descending by `score = round(1.0 - dist, 4)`.
  - **Why it exists:** Powers the `simple` and `semantic` dense retrieval strategies and the dense half of `hybrid`.
  - **How it works:** Validates `query`, `k > 0`, and non-empty collection, embeds `[query]`, queries Chroma for `min(k, total)` neighbors, converts cosine distance to similarity, and sorts descending.
- **`tokenize(text)`**
  - **Inputs:** Raw text string.
  - **Outputs:** List of lowercase alphanumeric word tokens.
  - **Why it exists:** Normalizes text for BM25 without stripping legal negations like `"no"` or `"not"`.
  - **How it works:** Runs `re.findall(r"\w+", text.lower())`.
- **`build_bm25(chunks)`**
  - **Inputs:** Ordered list of chunk dicts.
  - **Outputs:** `rank_bm25.BM25Okapi` index.
  - **Why it exists:** Pre-computes term frequencies and IDF weights in memory from the exact chunk list used by `hybrid`.
  - **How it works:** Validates non-empty `chunks` and passes `[tokenize(c["text"]) for c in chunks]` to `BM25Okapi`.
- **`bm25_search(query, bm25, chunks, k)`**
  - **Inputs:** `query`, `bm25` index, the exact same ordered `chunks` list used in `build_bm25`, and `k`.
  - **Outputs:** Top `k` non-zero-score result dicts sorted descending (`score` rounded to 4 decimals).
  - **Why it exists:** Captures exact statutory terms and section numbers that dense embeddings can blur.
  - **How it works:** Calls `bm25.get_scores(tokenize(query))`, verifies length matches `chunks`, sorts `(index, score)` descending, skips `score <= 0`, and returns up to `k` dicts.
- **`rrf_merge(result_lists, k)`**
  - **Inputs:** List of ranked result lists (`[dense_hits, bm25_hits]`), and `k`.
  - **Outputs:** Top `k` merged result dicts with `score = round(rrf_score, 6)`.
  - **Why it exists:** Combines dense cosine similarities and unbounded BM25 scores fairly by rank instead of incompatible raw scales.
  - **How it works:** Loops over every list with 1-based `rank`, accumulates `1.0 / (RRF_K + rank)` per `chunk_id`, sorts descending, and returns top `k`.
- **`hybrid_search(query, collection, bm25, chunks, k)`**
  - **Inputs:** `query`, Chroma `collection`, `bm25`, matching `chunks` list, and `k`.
  - **Outputs:** Top `k` fused result dicts.
  - **Why it exists:** Combines semantic recall from embeddings with exact-term precision from BM25.
  - **How it works:** Fetches `CANDIDATES` (`20`) hits from `dense_search` and `CANDIDATES` hits from `bm25_search`, then merges them via `rrf_merge(..., k)`.

**Interview line:** "Every retriever returns the exact same `{id, text, source, score}` contract, and `hybrid_search` uses Reciprocal Rank Fusion (`1 / (60 + rank)`) because cosine similarity and BM25 live on incompatible scales."

---

## `src/reranker.py`

**Purpose:** Lazy-loads the cross-encoder model and re-scores top hybrid candidates jointly with the query.

- **`get_reranker()`**
  - **Inputs:** None.
  - **Outputs:** Cached `CrossEncoder` instance (`cross-encoder/ms-marco-MiniLM-L-6-v2`).
  - **Why it exists:** Loads the cross-encoder weights only once per process, and only when the `rerank` method is actually invoked.
  - **How it works:** Initializes `CrossEncoder(RERANK_MODEL)` into module-level `_reranker` on first call.
- **`rerank(query, candidates, k)`**
  - **Inputs:** `query` string, `candidates` list (typically top `20` from hybrid), and `k`.
  - **Outputs:** Top `k` copied result dicts sorted descending by cross-encoder score (rounded to 4 decimals).
  - **Why it exists:** Improves top-1 ranking by reading `(query, chunk)` together through full transformer attention.
  - **How it works:** Returns `[]` on empty `candidates`, builds `(query, item["text"])` pairs, predicts scores with `show_progress_bar=False`, copies dicts with updated `"score"`, sorts descending, and slices `[:k]`.

**Interview line:** "Because cross-encoders attend across query and chunk together, `rerank` is ~40× slower than dense search—so we run it only on the top 20 hybrid candidates."

---

## `src/pipeline.py`

**Purpose:** Orchestrates loading, fingerprinting/caching, indexing, unified retrieval across all 4 methods, and a `--rebuild` / `--query` CLI.

- **`_compute_fingerprint(docs)`**
  - **Inputs:** List of document dicts.
  - **Outputs:** JSON-serializable dict of document names/lengths, chunking params, and `EMBED_MODEL`.
  - **Why it exists:** Detects whether documents or chunking config changed since the last build.
  - **How it works:** Builds a dictionary of `{source, length}` per doc plus the active `src/config.py` values.
- **`_try_load_cache(cache_path, fingerprint, client)`**
  - **Inputs:** Path to `chunks_cache.json`, current `fingerprint`, Chroma `client`.
  - **Outputs:** `(chunks_by_method, collections)` on valid cache hit, or `(None, None)`.
  - **Why it exists:** Makes Streamlit and MCP startup instant by skipping re-embedding when nothing changed.
  - **How it works:** Checks `cache_path.exists()`, verifies matching `"fingerprint"` and `"chunks"` key, and confirms both `"simple_chunks"` and `"semantic_chunks"` exist in Chroma.
- **`build_pipeline(rebuild=False)`**
  - **Inputs:** Boolean `rebuild` (`True` forces fresh chunking and indexing).
  - **Outputs:** Dict `{"chunks": {"simple": [...], "semantic": [...]}, "collections": {"simple": col, "semantic": col}, "bm25": bm25_obj}`.
  - **Why it exists:** Provides one setup function shared by the CLI, `eval/run_eval.py`, Streamlit, and the MCP server.
  - **How it works:** Loads documents, checks cache unless `rebuild=True`, rebuilds simple & semantic chunks + Chroma collections + `chunks_cache.json` on miss, and builds `BM25Okapi` in memory from `ADVANCED_CHUNKING` chunks.
- **`retrieve(pipeline, method, query, k=TOP_K)`**
  - **Inputs:** `pipeline` dict, `method` name, `query` string, `k`.
  - **Outputs:** Top `k` standard result dicts.
  - **Why it exists:** Exposes one uniform query interface across all 4 benchmark strategies.
  - **How it works:** Rejects unknown methods with `ValueError` listing `METHODS`, routes `"simple"`/`"semantic"` to `dense_search`, `"hybrid"` to `hybrid_search`, and `"rerank"` to `hybrid_search(..., CANDIDATES)` -> `rerank(..., k)`.

**Interview line:** "`build_pipeline` fingerprints doc sizes and config settings in `chunks_cache.json` so Streamlit and MCP start instantly, while `eval/run_eval.py` always passes `rebuild=True` for reproducible benchmarks."

---

## `src/generator.py`

**Purpose:** Builds citation-enforcing RAG prompts and optionally generates grounded answers using Google Gen AI (`google-genai`).

- **`build_prompt(question, results)`**
  - **Inputs:** `question` string and retrieved `results` dicts.
  - **Outputs:** Formatted prompt string (pure function, zero network calls).
  - **Why it exists:** Forces the LLM to stick strictly to retrieved chunks, cite `[source]`, and admit when the answer is absent.
  - **How it works:** Validates non-empty `question`, joins each chunk as `"[source] text"` with blank lines, and wraps them with the system rules and `QUESTION:`.
- **`generate_answer(question, results, api_key)`**
  - **Inputs:** `question`, `results`, and user `api_key`.
  - **Outputs:** Generated answer string.
  - **Why it exists:** Adds optional answer synthesis on top of Search without touching retrieval evaluation or CI.
  - **How it works:** Rejects empty `api_key`, returns `"I could not find this in the documents."` if `results` is empty, creates `genai.Client(api_key=...)`, and calls `client.models.generate_content` with `LLM_MODEL` and `temperature=0.0`.

**Interview line:** "`build_prompt` is a pure, offline-testable function enforcing `[file_name.txt]` citations, and `generate_answer` runs Gemini Flash at `temperature=0.0` only when a user supplies a key in the UI."

---

## `eval/metrics.py`

**Purpose:** Implements text normalization, chunking-independent evidence matching, Hit Rate, and Mean Reciprocal Rank (MRR).

- **`normalize_text(text)`**
  - **Inputs:** Any text string.
  - **Outputs:** Lowercased string with collapsed single spaces and stripped ends.
  - **Why it exists:** Prevents capitalization or line-wrap spacing differences from causing false negatives.
  - **How it works:** Runs `re.sub(r"\s+", " ", text.lower()).strip()`.
- **`chunk_has_evidence(chunk, question)`**
  - **Inputs:** Result dict `chunk` and question dict `question`.
  - **Outputs:** `True` if source matches and normalized evidence is a substring of chunk text, else `False`.
  - **Why it exists:** Grades retrieval fairly across different chunkers without relying on chunk IDs.
  - **How it works:** Checks `chunk["source"] == question["source_file"]` and `normalize_text(question["evidence"]) in normalize_text(chunk["text"])`.
- **`first_hit_rank(results, question)`**
  - **Inputs:** Ranked `results` list and `question` dict.
  - **Outputs:** 1-based integer rank of first matching chunk, or `None`.
  - **Why it exists:** Determines whether and how early a retriever surfaced the answer.
  - **How it works:** Iterates `enumerate(results, start=1)` and returns the first `rank` where `chunk_has_evidence` is `True`.
- **`hit_rate(ranks, k)`**
  - **Inputs:** List of ranks (`int | None`) and cutoff `k`.
  - **Outputs:** Float proportion of questions hit within top `k`.
  - **Why it exists:** Measures recall at rank `k` (`Hit@1` and `Hit@5`).
  - **How it works:** Validates non-empty `ranks` and `k > 0`, counts non-`None` ranks `<= k`, and divides by `len(ranks)`.
- **`mrr(ranks, k)`**
  - **Inputs:** List of ranks (`int | None`) and cutoff `k`.
  - **Outputs:** Float Mean Reciprocal Rank (`0.0` to `1.0`).
  - **Why it exists:** Rewards methods that place the right chunk at rank #1 instead of rank #5.
  - **How it works:** Sums `1.0 / rank` for non-`None` ranks `<= k` (`0` for misses) and divides by `len(ranks)`.

**Interview line:** "Using normalized verbatim `evidence` substrings in `eval/metrics.py` lets us compare fixed-window and semantic chunkers on the exact same ground truth."

---

## `eval/report.py`

**Purpose:** Formats benchmark metrics into JSON and Markdown tables and writes all `results/` output files.

- **`build_report_data(run_date, num_questions, metrics_by_method)`**
  - **Inputs:** Timestamp string, question count, per-method metrics dict.
  - **Outputs:** Complete JSON report dictionary containing `date`, `num_questions`, `settings`, and `metrics`.
  - **Why it exists:** Records exact config parameters alongside every run's scores for reproducibility.
  - **How it works:** Pulls active constants from `src/config.py` and nests them with `metrics_by_method`.
- **`build_table_one_lines(metrics_by_method)`**
  - **Inputs:** Per-method metrics dict.
  - **Outputs:** List of Markdown table lines (`Method | Hit@1 | Hit@5 | MRR | Avg latency ms | Chunks | Avg chunk chars`).
  - **Why it exists:** Shared by both `results.md` and `eval/run_eval.py` console output so formatting is never duplicated.
  - **How it works:** Formats percentages with 1 decimal (`* 100:.1f%`), MRR to 4 decimals, and latency/chunk length to 1 decimal.
- **`build_table_two_lines(metrics_by_method)`**
  - **Inputs:** Per-method metrics dict.
  - **Outputs:** Markdown table lines comparing `Direct Hit@5` vs `Paraphrased Hit@5`.
  - **Why it exists:** Surfaces how well each method generalizes beyond exact keyword overlap.
  - **How it works:** Formats `hit_at_5_direct` and `hit_at_5_paraphrased` as 1-decimal percentages.
- **`build_markdown_report(report_data)`**
  - **Inputs:** Dictionary from `build_report_data`.
  - **Outputs:** Full Markdown report string.
  - **Why it exists:** Creates the human-readable report appended to GitHub Actions `$GITHUB_STEP_SUMMARY`.
  - **How it works:** Joins title, date, settings line, Table 1, Table 2, and a 3-line `"How to read this"` note.
- **`write_reports(report_data, failures_by_method, results_dir=RESULTS_FOLDER)`**
  - **Inputs:** `report_data` dict, `failures_by_method` dict, output directory.
  - **Outputs:** None (writes files to disk).
  - **Why it exists:** Persists machine-readable JSON, Markdown summary, and per-method failure logs in one call.
  - **How it works:** Creates `results_dir` and writes `results.json`, `results.md`, and `failures_<method>.json` for each method.

**Interview line:** "`eval/report.py` centralizes formatting so the exact same Table 1 generator prints to the terminal, writes `results/results.md`, and renders inside the GitHub Actions job summary."

---

## `eval/run_eval.py`

**Purpose:** Runs the 50-question benchmark across all 4 methods, writes reports, updates baselines, and enforces the CI quality gate.

- **`init_pipeline()`**
  - **Inputs:** None.
  - **Outputs:** Rebuilt `pipeline` dict.
  - **Why it exists:** Ensures every benchmark run starts from a clean index build (`rebuild=True`).
  - **How it works:** Prints `"Building pipeline..."` and returns `build_pipeline(rebuild=True)`.
- **`load_questions()`**
  - **Inputs:** None (reads `QUESTIONS_FILE`).
  - **Outputs:** List of 50 question dicts.
  - **Why it exists:** Fails loudly if `data/questions.json` is missing or empty.
  - **How it works:** Checks existence, parses JSON, verifies non-empty list, and returns it.
- **`evaluate_method(pipeline, method, questions)`**
  - **Inputs:** `pipeline`, `method` string, `questions` list.
  - **Outputs:** `(ranks, latencies_ms, failures)` tuple.
  - **Why it exists:** Benchmarks one method consistently with warm-up isolation and failure capture.
  - **How it works:** Runs one unmeasured warm-up `retrieve()` call, then loops over `questions` timing `retrieve(..., TOP_K)` with `time.perf_counter()`, computes `first_hit_rank`, and records misses with `top_3` snippets.
- **`summarize_method(pipeline, method, questions, ranks, latencies_ms)`**
  - **Inputs:** `pipeline`, `method`, `questions`, `ranks`, `latencies_ms`.
  - **Outputs:** Summary metrics dictionary for that method.
  - **Why it exists:** Aggregates `Hit@1`, `Hit@5`, `MRR`, latency, question-type splits, and chunk stats.
  - **How it works:** Splits ranks into `direct` vs `paraphrased`, maps chunk list (`simple`/`semantic` vs `ADVANCED_CHUNKING`), and computes metrics via `eval/metrics.py`.
- **`write_baseline(metrics_by_method, run_date, results_dir=RESULTS_FOLDER)`**
  - **Inputs:** Metrics dict, timestamp, output dir.
  - **Outputs:** None (writes `results/baseline.json`).
  - **Why it exists:** Locks in approved Hit@5 scores so future PRs are checked against regressions.
  - **How it works:** Saves `{"date": run_date, "hit_at_5": {method: ...}}` to `results/baseline.json`.
- **`check_gate(metrics_by_method, results_dir=RESULTS_FOLDER)`**
  - **Inputs:** Metrics dict, results dir.
  - **Outputs:** `True` if gate passes, `False` if either failure threshold trips.
  - **Why it exists:** Acts as the automated CI pass/fail check on `GATED_METHOD` (`"rerank"`).
  - **How it works:** Warns if `rerank` trails `simple`, fails if `rerank` Hit@5 `< MIN_HIT_RATE` (`0.73`), and fails if `baseline.json` exists and Hit@5 drops below `baseline - MAX_ALLOWED_DROP` (`0.04`).
- **`main()`**
  - **Inputs:** CLI flags `--no-gate` and `--update-baseline`.
  - **Outputs:** Process exit code `0` on pass/`--no-gate`, `1` on gate failure.
  - **Why it exists:** Ties pipeline rebuild, evaluation, reporting, baseline saving, and gating into one CLI command.
  - **How it works:** Parses args, runs `evaluate_method` + `summarize_method` across `METHODS`, writes reports, prints Table 1, optionally writes baseline, and exits `1` if gated check fails.

**Interview line:** "`eval/run_eval.py` isolates a warm-up query so model loading never skews latency, logs every miss to `failures_<method>.json`, and fails CI with exit code 1 if `rerank` regresses below `0.73` or drops more than `0.04` from baseline."

---

## `scripts/prepare_docs.py`

**Purpose:** Extracts and cleans raw PDF and TXT files from `data/raw/` into uniform UTF-8 `.txt` documents in `data/docs/`.

- **`clean_text(raw_text)`**
  - **Inputs:** Raw extracted document text.
  - **Outputs:** Cleaned string with paragraph breaks preserved.
  - **Why it exists:** Fixes PDF line-wrap artifacts before chunking so words aren't broken across lines.
  - **How it works:** Normalizes `\r\n`/`\r` to `\n`, rejoins hyphenated words across line breaks (`infor-\nmation` -> `information`), splits on blank lines, flattens single newlines into spaces, collapses repeated spaces, and joins paragraphs with `\n\n`.
- **`extract_pdf(pdf_path)`**
  - **Inputs:** `Path` to a PDF file.
  - **Outputs:** `(joined_text, page_count)` tuple.
  - **Why it exists:** Reads multi-page legal PDFs cleanly using `pypdf`.
  - **How it works:** Iterates `PdfReader(pdf_path).pages`, calls `extract_text() or ""`, fails if 0 pages, and joins pages with `\n\n`.
- **`prepare_all()`**
  - **Inputs:** None (reads `RAW_FOLDER`, writes `DOCS_FOLDER`).
  - **Outputs:** None (writes `.txt` files and prints per-file summary).
  - **Why it exists:** Runs one-time preprocessing so slow PDF parsing stays out of the retrieval pipeline.
  - **How it works:** Lists sorted `.pdf`/`.txt` files in `RAW_FOLDER`, stops with a message if empty, cleans each file, fails if empty text results, writes `<stem>.txt` in UTF-8, and prints page/character counts.

**Interview line:** "`scripts/prepare_docs.py` normalizes PDFs once into clean UTF-8 text—repairing line-break hyphens while keeping paragraph breaks—so the entire benchmark and CI run directly on fast, reproducible `.txt` files."

---

## `app/streamlit_app.py` & `app/tabs.py`

**Purpose:** Provides an interactive 3-tab Streamlit web UI for single-method search (with optional Gemini answer generation), 4-method comparison, and benchmark reporting.

- **`app/streamlit_app.py`**
  - **`load_pipeline()`**: Cached with `@st.cache_resource(show_spinner=False)`; calls `build_pipeline(rebuild=False)` inside `st.spinner`, or shows an `st.error` naming setup commands and calls `st.stop()`.
  - **`_default_api_key()`**: Reads `GEMINI_API_KEY` from `os.environ` or git-ignored `.env` (using `PROJECT_ROOT`) strictly on the server without logging or sending it to the browser.
  - **`render_sidebar(pipeline)`**: Shows `"RAG Lab"`, 4 method summaries using `CHUNK_SIZE`/`CANDIDATES`, document and chunk counts, and either a `"configured on server"` badge (keeping `.env` hidden from the frontend) or an empty password input if no server key exists.
  - **`main()`**: Loads pipeline + sidebar key, creates `"Search"`, `"Compare methods"`, and `"Benchmark results"` tabs, and delegates rendering to `app/tabs.py`.
- **`app/tabs.py`**
  - **`render_search_tab(pipeline, api_key="")`**: Renders method selector + score caption, query input, `k` slider (`1`–`10`), `"Generate answer"` checkbox (disabled with hint if no API key), optional `generate_answer()` output above results, and expandable ranked chunks.
  - **`_load_benchmark_questions()`**: Reads `QUESTIONS_FILE` safely, returning `[]` if missing.
  - **`_render_compare_column(col, pipeline, method, query_text, chosen_q)`**: Fetches `TOP_K` (`5`) hits, displays `"HIT at rank N"` (green) or `"MISS in top 5"` (red) when a benchmark question is selected, shows top `3` hits with `"contains the answer"` labels (`chunk_has_evidence`), `300`-char previews, and `"Full text"` expanders.
  - **`render_compare_tab(pipeline)`**: Renders `"(type my own)"` + 50 benchmark questions dropdown, custom query input, and 4 side-by-side method columns on clicking `"Compare"`.
  - **`render_benchmark_tab()`**: Reads `results/results.json` (or shows `st.info`), displays metrics `st.dataframe`, Hit@5 `st.bar_chart`, and per-method `"Failed questions"` expanders from `results/failures_<method>.json`.

**Interview line:** "The Streamlit app appends the repo root to `sys.path`, caches `build_pipeline(rebuild=False)` once via `@st.cache_resource`, and isolates optional Gemini answer generation strictly to the Search tab without ever logging keys."

---

## `mcp_server/server.py`

**Purpose:** Exposes `search_documents` and `list_documents` as standard MCP `stdio` tools so desktop AI clients like Claude Desktop can search the indexed legal corpus.

- **`get_pipeline()`**: Lazy-loads and caches `build_pipeline(rebuild=False)` on the first search call so importing `server.py` loads zero ML models; logs progress to `sys.stderr`.
- **`format_results(results)`**: Formats retrieved dicts as `[rank] source=<file> score=<score>\n<text>` separated by `\n---\n` (or `"No matching chunks found."` if empty).
- **`run_search(query, method="rerank", k=TOP_K)`**: Validates non-empty `query` and valid `method in METHODS`, clamps `k` to `1..10`, calls `retrieve(get_pipeline(), method, query, k=clamped_k)`, and returns `format_results`.
- **`list_docs()`**: Calls `load_documents()` (no ML models needed) and returns bullet lines with each file's name and character count.
- **`search_documents(query: str, method: str = "rerank", k: int = TOP_K) -> str`**: `@mcp.tool()` wrapper with LLM-facing docstring delegating to `run_search`.
- **`list_documents() -> str`**: `@mcp.tool()` wrapper with LLM-facing docstring delegating to `list_docs`.

**Interview line:** "In `mcp_server/server.py`, all logs go to `stderr` because `stdout` is the JSON-RPC channel, models lazy-load on the first tool call, and plain helper functions let `pytest` verify validation offline."

---

## Request Flow: One Question Across All 4 Methods

Trace the question: **`"What is a Consent Manager under the Digital Personal Data Protection Act?"`** entering `retrieve(pipeline, method, query, k=5)` in `src/pipeline.py`:

1. **`method = "simple"`**
   - `retrieve()` dispatches to `dense_search(query, pipeline["collections"]["simple"], 5)` in `src/retrievers.py`.
   - `embed([query])[0]` in `src/embedder.py` turns the question into a 384-d unit vector.
   - ChromaDB searches the `simple_chunks` collection (1,706 fixed 500-char chunks) by cosine distance, returns top 5 IDs/texts/metadata/distances, and converts `score = round(1.0 - dist, 4)`.
2. **`method = "semantic"`**
   - `retrieve()` dispatches to `dense_search(query, pipeline["collections"]["semantic"], 5)`.
   - Same query vector searches the `semantic_chunks` collection (1,825 sentence-grouped chunks), returning complete clauses instead of mid-word slices, scored by `1 - cosine_distance`.
3. **`method = "hybrid"`**
   - `retrieve()` dispatches to `hybrid_search(query, semantic_col, pipeline["bm25"], semantic_chunks, 5)` in `src/retrievers.py`.
   - `dense_search` fetches top `20` (`CANDIDATES`) semantic chunks; `tokenize(query)` + `bm25_search` fetches top `20` keyword-matching chunks from the exact same `semantic_chunks` list.
   - `rrf_merge` scores every chunk ID appearing in either list by `sum(1 / (60 + rank))`, sorts descending, and returns the top `5`.
4. **`method = "rerank"`**
   - `retrieve()` first calls `hybrid_search(..., k=CANDIDATES)` to gather the top `20` hybrid candidates.
   - `rerank(query, candidates, 5)` in `src/reranker.py` lazy-loads `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) and scores all `20` `(query, chunk_text)` pairs jointly.
   - Candidates are re-sorted by the cross-encoder relevance logit (rounded to 4 decimals), and the top `5` are returned—either directly to the CLI/evaluator, into a Streamlit expander, as a formatted MCP string to Claude Desktop, or into `build_prompt()` for optional Gemini citation synthesis.
