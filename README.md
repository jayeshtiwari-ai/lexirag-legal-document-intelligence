# LexiRAG – Hybrid RAG-Based Legal Document Intelligence and Retrieval Benchmark

[![RAG Evaluation](https://github.com/jayeshtiwari-ai/lexirag-legal-document-intelligence/actions/workflows/eval.yml/badge.svg)](https://github.com/jayeshtiwari-ai/lexirag-legal-document-intelligence/actions/workflows/eval.yml)

**LexiRAG** is an end-to-end Retrieval-Augmented Generation (RAG) benchmark built from scratch in plain Python—with no LangChain or LlamaIndex—to measure how four retrieval strategies perform across 50 legal questions grounded in four Indian legal documents (*Digital Personal Data Protection Act, 2023*, *Information Technology Act, 2000*, *Bharatiya Nyaya Sanhita, 2023*, and *PRIA Analysis of CIC Judgments on the RTI Act, 2005*). It includes a reproducible evaluation pipeline, an automated GitHub Actions quality gate, an interactive Streamlit demo (with optional Gemini cited-answer generation), and an MCP stdio server so desktop AI clients like Claude Desktop can search the indexed statutes directly.

### What this project shows
- **Measurable retrieval engineering**: Compares `simple`, `semantic`, `hybrid` (Dense + BM25 via RRF), and `rerank` (CrossEncoder) side-by-side on Hit@1, Hit@5, MRR, and latency using a validated 50-question evidence benchmark.
- **Production-style quality gate**: Runs `pytest` and the full 50-question benchmark on every push and pull request in GitHub Actions, blocking regressions below `MIN_HIT_RATE` (`0.73`) or `baseline - 0.04`.
- **Clean, framework-free integration**: Exposes the exact same retrieval pipeline through a 3-tab Streamlit UI, an optional Gemini Flash citation generator, and a standard MCP (`stdio`) tool server.

---

## 2. Results at a Glance

The tables below come directly from [results/results.md](results/results.md) (`2026-12-11`, 50 questions, `top_k=5`, `candidates=20`, `chunk_size=500`, `overlap=50`, `semantic_threshold=0.4`):

| Method | Hit@1 | Hit@5 | MRR | Avg latency ms | Chunks | Avg chunk chars |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| simple | 34.0% | 62.0% | 0.4463 | 11.4 | 1706 | 499.4 |
| semantic | 60.0% | 82.0% | 0.6787 | 11.2 | 1825 | 418.9 |
| hybrid | 52.0% | 80.0% | 0.6380 | 17.5 | 1825 | 418.9 |
| rerank | 72.0% | 78.0% | 0.7467 | 443.9 | 1825 | 418.9 |

| Method | Direct Hit@5 | Paraphrased Hit@5 |
| --- | ---: | ---: |
| simple | 83.3% | 30.0% |
| semantic | 93.3% | 65.0% |
| hybrid | 96.7% | 55.0% |
| rerank | 100.0% | 45.0% |

**What the numbers show:**
- **Best ranker vs. best recall**: Cross-encoder `rerank` achieved the highest **Hit@1 (72.0%)**, highest **MRR (0.7467)**, and **100.0% Direct Hit@5**, more than doubling `simple` chunking's Hit@1 (`34.0%`). However, `semantic` achieved the highest overall **Hit@5 (82.0%)**, ahead of `hybrid` (`80.0%`) and `rerank` (`78.0%`).
- **Gain over baseline**: Switching from fixed-window `simple` chunking (`62.0%` Hit@5) to sentence-similarity `semantic` chunking (`82.0%` Hit@5) added 20 percentage points (10 more questions answered in top 5).
- **Latency cost**: `rerank` averages **443.9 ms** per query on CPU—roughly **40×** slower than `semantic` (`11.2 ms`) and **25×** slower than `hybrid` (`17.5 ms`)—because the cross-encoder runs neural inference jointly over 20 `(query, chunk)` pairs at query time.
- **Paraphrased questions**: On the 20 `paraphrased` questions (everyday wording instead of legal terms), `semantic` scored highest (**65.0%**), while `hybrid` (`55.0%`) and `rerank` (`45.0%`) lost ground because BM25 and the MS MARCO cross-encoder can favor surface keyword matches over legal meaning.
- **Honest tuning & answer-key notes**: Lowering `SEMANTIC_THRESHOLD` from `0.5` to `0.4` improved `rerank` Hit@1 (`66% → 72%`) and MRR (`0.713 → 0.747`). Hit@5 changes were within one question, and tuning used the same 50 questions as evaluation. In addition, **Q47** (`PRIA-AnalysisOf-CIC-Judgements.txt`) was reworded to specify the slum clearance complaint because the document states the delayed-reply fee rule in two places (Section 7(6) quote and commentary), which caused an ambiguous miss.

---

## 3. Architecture

### Complete Program & Data Flow Flowchart

```mermaid
flowchart TD
    Raw["1. Raw PDFs & TXT (data/raw)"] --> Prep["scripts/prepare_docs.py (pypdf + clean_text)"]
    Prep --> Docs["2. Cleaned UTF-8 Text (data/docs/*.txt)"]
    Docs --> Loader["src/loader.py: load_documents()"]
    Loader --> Pipe["src/pipeline.py: build_pipeline()"]

    Pipe --> Cache{"chunks_cache.json fingerprint matches & rebuild=False?"}
    Cache -- "Yes (fast startup)" --> LoadDB["Load cached chunks + ChromaDB collections"]
    Cache -- "No (build/rebuild)" --> ChkS["src/chunkers.py: simple_chunk (1,706 chunks)"]
    Cache -- "No (build/rebuild)" --> ChkSem["src/chunkers.py: semantic_chunk + embedder (1,825 chunks)"]

    ChkS --> IdxS["src/indexer.py -> ChromaDB: simple_chunks"]
    ChkSem --> IdxSem["src/indexer.py -> ChromaDB: semantic_chunks"]
    IdxS --> BM25["src/retrievers.py: build_bm25 (in-memory on semantic chunks)"]
    IdxSem --> BM25
    LoadDB --> BM25

    BM25 --> Ret["src/pipeline.py: retrieve(pipeline, method, query, k)"]
    Query["User / Eval / MCP Query"] --> Ret

    Ret -- "simple" --> D1["dense_search on simple_chunks"]
    Ret -- "semantic" --> D2["dense_search on semantic_chunks"]
    Ret -- "hybrid" --> H["dense_search(20) + bm25_search(20) -> rrf_merge(k=60)"]
    Ret -- "rerank" --> R["hybrid_search(20) -> src/reranker.py: CrossEncoder"]

    D1 & D2 & H & R --> Out["Standard Result Dicts: {id, text, source, score}"]

    Out --> Eval["eval/run_eval.py + eval/metrics.py -> results/ + CI Gate"]
    Out --> UI["app/streamlit_app.py (Search / Compare / Results / My situation)"]
    UI -- "Server-side .env Key" --> Gen["src/generator.py + src/situation.py: Gemini Flash (temp=0)"]
    Out --> MCP["mcp_server/server.py (stdio JSON-RPC) -> Claude Desktop"]
```

### Complete Data & Program Flow

1. **Phase 1 — Document Preparation (`scripts/prepare_docs.py` -> `data/docs/`)**
   - *Data in*: Raw `.pdf` and `.txt` files in `data/raw/`.
   - *Processing*: `extract_pdf()` reads pages via `pypdf`; `clean_text()` rejoins line-break hyphens (`infor-\nmation` → `information`), flattens single newlines, collapses spaces, and keeps `\n\n` paragraph breaks.
   - *Data out*: UTF-8 plain text files in `data/docs/*.txt`.
2. **Phase 2 — Loading, Chunking, Indexing & Caching (`src/loader.py` -> `src/pipeline.py`)**
   - *Loading*: `load_documents()` reads sorted `.txt` files into `[{"source": filename, "text": content}]`.
   - *Fingerprinting*: `_compute_fingerprint()` hashes document lengths, chunk settings, and `EMBED_MODEL`. If `rebuild=False` and `chroma_db/chunks_cache.json` + both Chroma collections match, startup skips embedding.
   - *Building*: Otherwise, `chunk_documents()` creates `1,706` `simple` chunks and `1,825` `semantic` chunks (each `{id, text, source, method}`), `build_index()` embeds them in batches of 64 via `src/embedder.py` into cosine-space ChromaDB collections (`simple_chunks`, `semantic_chunks`), and saves `chunks_cache.json`.
   - *In-memory lexical index*: `build_bm25()` always builds a fresh `BM25Okapi` index in memory from the `ADVANCED_CHUNKING` (`semantic`) chunks and returns the `pipeline` dict (`chunks`, `collections`, `bm25`).
3. **Phase 3 — Query Execution (`src/pipeline.py: retrieve()` -> `src/retrievers.py` & `src/reranker.py`)**
   - Every retriever returns the exact same ranked contract: `[{"id", "text", "source", "score"}]`.
   - `simple` / `semantic` embed the query once and run `dense_search()` against their respective ChromaDB collection (`score = 1 - cosine_distance`).
   - `hybrid` fetches `CANDIDATES=20` hits from `dense_search()` and `20` from `bm25_search()`, then fuses ranks via `rrf_merge(..., RRF_K=60)`.
   - `rerank` takes `hybrid`'s top `20` candidates and passes every `(query, text)` pair through `CrossEncoder`, returning the top `k` sorted by relevance logit.
4. **Phase 4 — Benchmark & CI Quality Gate (`eval/run_eval.py` -> `eval/metrics.py`, `eval/report.py`)**
   - `init_pipeline()` calls `build_pipeline(rebuild=True)` for reproducibility, loads the 50 questions from `data/questions.json`, warms up each method, and times all 50 queries with `time.perf_counter()`.
   - `first_hit_rank()` and `chunk_has_evidence()` check normalized `evidence` substrings against retrieved chunks; `write_reports()` outputs `results/results.json`, `results/results.md`, and `results/failures_<method>.json`.
   - `check_gate()` exits with code `1` in local runs or `.github/workflows/eval.yml` CI if `rerank` Hit@5 falls below `MIN_HIT_RATE` (`0.73`) or `baseline.json - MAX_ALLOWED_DROP` (`0.04`).
5. **Phase 5 — User & Agent Delivery (`app/` and `mcp_server/`)**
   - **Streamlit UI (`app/streamlit_app.py` + `app/tabs.py` + `app/situation_tab.py`)**: Caches `build_pipeline(rebuild=False)` via `@st.cache_resource`, serves 4 tabs (*Search*, *Compare methods*, *Benchmark results*, *My situation*), keeps any `.env` `GEMINI_API_KEY` strictly on the server (never sent to the browser), and optionally calls `src/generator.py` / `src/situation.py` (`gemini-3.6-flash`, `temperature=0.0`).
   - **MCP Server (`mcp_server/server.py`)**: Lazy-loads `build_pipeline(rebuild=False)` on first search, keeps logs strictly on `stderr`, and serves `list_documents` and `search_documents` over `stdio` JSON-RPC to Claude Desktop or MCP Inspector.

### Repository Layout
- **`src/config.py`**: Single source of truth for all paths, model names (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`, `gemini-3.6-flash`), chunking sizes, retrieval constants, and gate thresholds.
- **`src/loader.py`**: Reads sorted `.txt` files from `data/docs/` and fails loudly if missing or empty.
- **`src/chunkers.py`**: Implements `simple_chunk` (fixed sliding window) and `semantic_chunk` (sentence-embedding similarity boundaries).
- **`src/embedder.py`**: Lazy-loads `SentenceTransformer` once and returns L2-normalized embedding vectors.
- **`src/indexer.py`**: Builds and loads persistent cosine-distance collections in `chroma_db/`.
- **`src/retrievers.py`**: Implements `dense_search`, `tokenize`, `build_bm25`, `bm25_search`, `rrf_merge`, and `hybrid_search`.
- **`src/reranker.py`**: Lazy-loads `CrossEncoder` and re-scores top-20 hybrid candidates down to top `k`.
- **`src/pipeline.py`**: Coordinates caching (`chroma_db/chunks_cache.json` with config fingerprint), indexing, `retrieve()`, and a `--rebuild` / `--query` CLI.
- **`src/generator.py`**: Shared Gemini Flash client (`call_gemini` with rate-limit/API error handling), grounded prompt builder, and `[source]`-cited answer generator.
- **`src/situation.py`**: Implements the **My situation** pipeline—anonymized 3-query rewriting, multi-query `rerank` deduplication (top 8 chunks), and structured legal-information guidance with `[file, chunk N]` citations and statutory-date warnings.
- **`scripts/prepare_docs.py`**: Extracts text from raw PDFs/TXT in `data/raw/`, repairs hyphenated line breaks, preserves paragraphs, and writes `data/docs/*.txt`.
- **`eval/metrics.py`**, **`eval/report.py`**, **`eval/run_eval.py`**: Computes `Hit@1`, `Hit@5`, `MRR`, latency, writes `results/`, and enforces the CI quality gate.
- **`app/streamlit_app.py`**, **`app/tabs.py`**, **`app/situation_tab.py`**: 4-tab Streamlit UI (*Search*, *Compare methods*, *Benchmark results*, *My situation*) with server-side `.env` key handling.
- **`mcp_server/server.py`**: MCP `stdio` server exposing `search_documents` and `list_documents` tools.
- **`tests/`**: 26 `pytest` unit, integration, and answer-key validation tests (`test_chunkers.py`, `test_dense_search.py`, `test_retrievers.py`, `test_pipeline.py`, `test_metrics.py`, `test_questions.py`, `test_mcp_helpers.py`, `test_generator.py`).
- **`.github/workflows/eval.yml`**: GitHub Actions workflow running `pytest -q` and `python -m eval.run_eval` on pushes and PRs.
- **`data/`** & **`results/`**: Cleaned `.txt` corpus (`data/docs/`), 50-question answer key (`data/questions.json`), and committed benchmark outputs (`results/results.json`, `results/results.md`, `results/baseline.json`, `results/failures_*.json`).
- **`AGENT_RULES.md`**, **`pytest.ini`**, **`requirements.txt`**, **`.env.example`**, **`.gitignore`**: Coding rules, test config, pinned dependencies, and environment templates.

---

## 4. How Each Method Works (with Worked Examples)

1. **Simple Chunking (`simple_chunk`)**
   - Slides a 500-character window across the text, advancing by `500 - 50 = 450` characters each step so adjacent chunks overlap by 50 characters.
   - *Example*: A 950-character section becomes Chunk 0 (`chars 0–500`) and Chunk 1 (`chars 450–950`), sharing `chars 450–500`.
2. **Semantic Chunking (`semantic_chunk`)**
   - Splits text into sentences, embeds every sentence in one batch, and computes cosine similarity between adjacent sentences. It splits into a new chunk when similarity drops below `0.4` (and current length `>= 200` chars) or before exceeding `800` chars.
   - *Example*: Two sentences on `"Consent Manager"` (`sim = 0.72 >= 0.4`) stay together; the next sentence starting `"Penalties..."` (`sim = 0.28 < 0.4`) begins a new chunk.
3. **Dense Search (`simple` and `semantic` methods)**
   - Embeds the query with `all-MiniLM-L6-v2` and queries ChromaDB for top `k` nearest vectors using cosine distance. Score = `1 - distance`.
   - *Example*: If ChromaDB returns cosine distance `0.2700`, the reported score is `1 - 0.2700 = 0.7300`.
4. **BM25 Keyword Search (`bm25_search`)**
   - Lowercases text and extracts word tokens (`\w+`) with no stop-word removal (keeping legal words like `"no"` and `"not"`). `BM25Okapi` scores chunks by term frequency and inverse document frequency, skipping zero-score chunks.
   - *Example*: Query `"affray"` matches the exact BNS section defining affray with score `4.8120`, while documents without `"affray"` score `0` and are skipped.
5. **Hybrid Search with Reciprocal Rank Fusion (`hybrid`)**
   - Fetches top `20` results from `dense_search` and top `20` from `bm25_search` (built on the same semantic chunks), then fuses ranks using RRF with smoothing constant `RRF_K = 60`:
     $$\text{RRF\_score}(d) = \sum_{L \in \{\text{dense}, \text{bm25}\}} \frac{1}{60 + \text{rank}_L(d)}$$
   - *Example*: A chunk ranked **#2** by dense search and **#1** by BM25 receives `1 / (60 + 2) + 1 / (60 + 1) = 0.016129 + 0.016393 = 0.032522`, beating a chunk ranked #1 in only one list (`0.016393`).
6. **Cross-Encoder Reranking (`rerank`)**
   - Takes the top `20` candidates from `hybrid` and passes each `(query, chunk_text)` pair jointly into `cross-encoder/ms-marco-MiniLM-L-6-v2`, then sorts by the cross-encoder relevance logit and returns top `k`.
   - *Example*: Hybrid ranks `[chunk_A, chunk_B]` at `#1` and `#2`; reading query + text together lets the cross-encoder score `chunk_B` at `2.8535` vs `chunk_A` at `2.1521`, promoting `chunk_B` to `#1`.

---

## 5. How the Evaluation Works

- **Evidence-phrase answer key (`data/questions.json`)**: Instead of tying answers to fixed chunk IDs (which differ between `simple` and `semantic` chunkers), each of the 50 questions stores an exact verbatim `evidence` substring (`>= 25` chars) and expected `source_file`. After normalizing whitespace and case, any retrieved chunk containing that substring from the matching file counts as a hit—making the grading completely **chunking-independent**.
- **Question types**: `30` **direct** questions reuse statutory terms from the text, while `20` **paraphrased** questions use everyday wording to test semantic generalization.
- **Metrics (`eval/metrics.py`)**:
  - **Hit@1 / Hit@5**: Fraction of questions whose first matching chunk appears at rank `<= 1` or `<= 5`.
  - **MRR (Mean Reciprocal Rank)**: Average of `1 / rank` for hits within top `k` (`0` for misses).
  - *Worked example*: Given first-hit ranks `[1, 3, None, 2]`:
    - `Hit@2` = `2 / 4 = 0.50` (ranks `1` and `2` are `<= 2`)
    - `MRR@3` = `(1/1 + 1/3 + 0 + 1/2) / 4 = 0.4583`
- **Latency**: Each method runs one unmeasured warm-up query so model loading is excluded, then times all 50 queries with `time.perf_counter()` in milliseconds.
- **Chunk-size fairness note**: If one method used giant 2,000-character chunks while another used 300-character chunks, the giant-chunk method would trivially win Hit@5 by stuffing more text into each slot. Here, `simple` (`499.4` chars avg) and `semantic` (`418.9` chars avg) stay within ~80 characters of each other (and well below `all-MiniLM-L6-v2`'s ~1,000-char / 256-token truncation limit), so `semantic`'s +20% Hit@5 gain comes from cleaner sentence boundaries, not larger chunks.

---

## 6. CI Quality Gate

The workflow in [.github/workflows/eval.yml](.github/workflows/eval.yml) runs on every `push` to `main`, every `pull_request`, and manual `workflow_dispatch`:
1. Runs `pytest -q` (26 unit, integration, and answer-key validation tests).
2. Runs `python -m eval.run_eval` (rebuilds indexes fresh and evaluates all 50 questions).
3. Publishes `results/results.md` to the GitHub Actions job summary and uploads `results/` as an artifact (`if: always()`).

**Gate failure conditions** (checked on `GATED_METHOD = "rerank"`):
1. `rerank` Hit@5 `< MIN_HIT_RATE` (`0.73`), **or**
2. `rerank` Hit@5 `< baseline - MAX_ALLOWED_DROP` (`0.78 - 0.04 = 0.74` from `results/baseline.json`).
*(If `rerank` scores lower than `simple`, a warning is printed without failing the build.)*

**Updating the baseline** after an intentional improvement:
```powershell
python -m eval.run_eval --update-baseline
```

**CI Screenshots** *(TODO: add screenshots after pushing to GitHub)*:
- Green passing run: `docs/ci-green.png` *(TODO: fill after running in GitHub Actions)*
- Red failing gate proof (`MIN_HIT_RATE = 0.99` on PR): `docs/ci-red.png` *(TODO: fill after running in GitHub Actions)*

---

## 7. Quick Start

```powershell
# 1. Clone and enter the repository
git clone https://github.com/jayeshtiwari-ai/lexirag-legal-document-intelligence.git
cd lexirag-legal-document-intelligence

# 2. Create and activate virtual environment, then install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 3. (Optional if adding new PDFs) Put .pdf/.txt files in data/raw/ and extract text
python -m scripts.prepare_docs

# 4. Build chunk cache, ChromaDB collections, and BM25 index
python -m src.pipeline --rebuild

# 5. Run all tests
pytest -v

# 6. Run the 50-question evaluation benchmark and quality gate
python -m eval.run_eval

# 7. Launch the Streamlit web demo
streamlit run app/streamlit_app.py

# 8. Run or inspect the MCP server
npx @modelcontextprotocol/inspector python mcp_server/server.py
```

### Connecting to Claude Desktop (`claude_desktop_config.json`)
- **Windows** (`%APPDATA%\Claude\claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "lexirag": {
      "command": "C:\\Users\\Jayesh\\Desktop\\lexirag-legal-document-intelligence\\.venv\\Scripts\\python.exe",
      "args": [
        "C:\\Users\\Jayesh\\Desktop\\lexirag-legal-document-intelligence\\mcp_server\\server.py"
      ]
    }
  }
}
```
- **Mac / Linux** (`~/Library/Application Support/Claude/claude_desktop_config.json` or `~/.config/Claude/claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "lexirag": {
      "command": "/path/to/lexirag-legal-document-intelligence/.venv/bin/python",
      "args": [
        "/path/to/lexirag-legal-document-intelligence/mcp_server/server.py"
      ]
    }
  }
}
```

---

## 8. Optional: Answer Generation & "My Situation" Mode

`src/generator.py` and `src/situation.py` add optional grounded answer synthesis on top of retrieved chunks using the official `google-genai` SDK (`LLM_MODEL = "gemini-3.6-flash"` at `temperature = 0.0`).
- **Search tab ("Generate answer")**: Prompts instruct Gemini to answer **only** from the retrieved chunks, cite `[source_file]` after every fact, and reply `"I could not find this in the documents."` when the context lacks the answer.
- **My situation tab (`src/situation.py` + `app/situation_tab.py`)**:
  1. Shows a privacy warning above the input box telling users not to enter names, ID numbers, or sensitive details.
  2. Gemini rewrites the plain-English description into **3 anonymized legal search queries** (treating user text strictly as data, stripping names/numbers).
  3. Runs `rerank` retrieval across all 4 documents for each query, deduplicates by chunk ID, and keeps the top **8** chunks.
  4. Generates a 5-part grounded answer (*What may apply*, *Sources cited* as `[file name, chunk number]`, *Facts that are missing*, *What the documents do not cover*, and a non-legal-advice *Note*), explicitly flagging that DPDP Act sections 3–17 start on **13 May 2027** (not yet in force) and **PRIA (2007)** is an older RTI analysis rather than current law, with exact supporting chunks shown below.
- **API key security**: When `GEMINI_API_KEY` is configured in `.env` or the server environment, `app/streamlit_app.py` keeps it strictly on the Python backend and displays `"Gemini API: configured on server"` in the sidebar without ever sending the key to the browser frontend. Neither CI nor `eval/run_eval.py` ever calls an LLM, and user descriptions/answers are never saved or logged.

---

## 9. Failure Analysis

| Question | Expected | What was retrieved | Why it failed |
| --- | --- | --- | --- |
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |
| TODO | TODO | TODO | TODO |

---

## 10. Limitations

- **Small corpus & question set**: Only 50 questions across 4 Indian legal documents in a single collection.
- **Strict substring grading**: Because `chunk_has_evidence` requires the exact normalized `evidence` phrase inside a single chunk, evidence split across a chunk boundary counts as a miss for every method.
- **In-sample tuning bias**: Parameters like `SEMANTIC_THRESHOLD = 0.4` (and clarifying Q47) were checked on the same 50 questions used for evaluation, so reported scores may be slightly optimistic.
- **Retrieval-only evaluation**: The benchmark scores chunk retrieval (`Hit@k`, `MRR`), not final LLM answer faithfulness or hallucination rate.
- **English only**: Both embedding and cross-encoder models are English-focused.

---

## 11. Future Work

- Expand to a larger corpus (e.g., 50+ acts, rules, and judgments) with a separate held-out test set that is never used during tuning.
- Add query rewriting or **HyDE** (Hypothetical Document Embeddings) to bridge the vocabulary gap on paraphrased everyday-language queries.
- Support metadata filtering (act name, section number, year) before vector/BM25 search.
- Add an **LLM-as-judge** evaluation pass to score answer faithfulness and citation accuracy when generation is enabled.
- Containerize and deploy the Streamlit app and streamable-HTTP MCP endpoint.

---

## 12. Glossary

- **Embedding**: A fixed-length list of numbers (384 floats here) representing the meaning of text.
- **Cosine similarity**: A score (`-1` to `1`) measuring the angle between two embedding vectors; for normalized vectors it equals their dot product.
- **Chunk**: A smaller piece of a document indexed so search returns focused passages instead of whole 200-page PDFs.
- **BM25**: A classic keyword ranking formula that rewards rare matching terms and term frequency while penalizing overly long chunks.
- **RRF (Reciprocal Rank Fusion)**: A rank-based merging formula (`1 / (k + rank)`) that combines lists from incompatible scoring systems like BM25 and cosine similarity.
- **Bi-encoder**: An embedding model that encodes query and chunk separately (fast, vectors can be pre-computed).
- **Cross-encoder**: A transformer that reads `[query + chunk]` together (much slower, so used only to rerank top-20 candidates).
- **Hit@k**: The percentage of questions where at least one correct chunk appears in the top `k` results.
- **MRR (Mean Reciprocal Rank)**: Average of `1 / rank` of the first correct hit across all questions; rewards ranking the right chunk at #1 rather than #5.
- **Vector database**: A specialized store (here ChromaDB) that indexes embeddings for fast nearest-neighbor search.
- **MCP (Model Context Protocol)**: An open JSON-RPC standard allowing AI apps like Claude Desktop to discover and call external tools cleanly.

---

## 13. Explain It in 60 Seconds

> "I built **LexiRAG**, a retrieval benchmark and MCP tool server for Indian legal documents, written in plain Python without LangChain so I could control every piece. I extracted and cleaned four legal PDFs—like the DPDP Act 2023 and Bharatiya Nyaya Sanhita—and wrote a 50-question answer key using exact verbatim evidence phrases so grading works fairly across different chunkers. I benchmarked four strategies: fixed 500-character simple chunks, sentence-similarity semantic chunks, hybrid search combining ChromaDB dense vectors and BM25 with Reciprocal Rank Fusion, and cross-encoder reranking. Semantic chunking lifted Hit@5 from 62% to 82%, and cross-encoder reranking pushed Hit@1 to 72% and MRR to 0.747, though at ~440 ms latency versus 10 ms for semantic search. Finally, I wired the benchmark into GitHub Actions as a CI quality gate that blocks regressions, built a 3-tab Streamlit demo with optional Gemini Flash cited answers, and exposed the retriever as an MCP server for Claude Desktop."

---

## 14. Interview Q&A

1. **Why did you pick `CHUNK_SIZE = 500` and `SEMANTIC_MAX_CHARS = 800`?**
   `all-MiniLM-L6-v2` silently truncates inputs beyond ~256 tokens (~1,000 characters), so keeping semantic chunks under 800 chars ensures the entire chunk is embedded, while 500-char simple chunks stay in a comparable range for a fair benchmark.
2. **Why `RRF_K = 60` in hybrid search?**
   BM25 scores (unbounded positive numbers) and cosine similarities (`0..1`) cannot be summed directly. RRF turns each list into `1 / (60 + rank)`, and `k = 60` is the standard smoothing constant that prevents a #1 rank in one list from completely dominating consensus items appearing in both lists.
3. **What is the difference between a bi-encoder and a cross-encoder?**
   A bi-encoder embeds queries and documents independently so document vectors can be pre-indexed in ChromaDB (`~10 ms` query time). A cross-encoder feeds query and chunk together through full attention (`~440 ms` for 20 candidates), giving sharper top-1 precision at higher latency.
4. **Why measure both Hit@k and MRR?**
   Hit@5 tells us whether the answer made it into the LLM's context window at all, while MRR (and Hit@1) tells us how close to #1 the best chunk landed—which matters because `semantic` led Hit@5 (`82%`) while `rerank` led Hit@1 (`72%`) and MRR (`0.7467`).
5. **Why did you avoid LangChain or LlamaIndex?**
   Building chunking, ChromaDB indexing, BM25, RRF, and cross-encoder reranking directly in ~50–135 line Python modules removes abstraction overhead, avoids dependency bloat, and makes every failure mode easy to debug and explain.
6. **Why grade with verbatim evidence phrases instead of chunk IDs?**
   Simple and semantic chunkers produce completely different chunk boundaries and IDs. Matching a normalized `>= 25`-char verbatim substring from the expected source file scores every method on the exact same ground truth.
7. **What does the GitHub Actions quality gate actually protect against?**
   It runs `pytest` plus the full 50-question benchmark on every PR and fails if `rerank` Hit@5 drops below `0.73` (`MIN_HIT_RATE`) or drops more than `0.04` (`2` questions) below the committed `results/baseline.json`.
8. **What would change if you scaled from 4 documents to 1,000 documents?**
   BM25 in memory and brute-force rebuilding on every CI run wouldn't scale—I would move BM25/lexical search to a persistent inverted index (e.g., Elasticsearch/OpenSearch or SQLite FTS5), index incrementally instead of `--rebuild`, add metadata pre-filtering, and cache embeddings.
9. **How does an MCP server differ from a normal REST API?**
   A REST API exposes fixed HTTP endpoints for web apps you wire manually. An MCP server advertises self-describing tools (`search_documents`, `list_documents`) and schemas over `stdio` JSON-RPC so any compatible AI client like Claude Desktop can discover and invoke them autonomously.
10. **What are the biggest weaknesses of this project?**
    Only 50 questions on 4 documents, tuning `SEMANTIC_THRESHOLD = 0.4` on the same 50 questions without a hold-out split, and paraphrased queries lagging direct queries (`45%–65%` vs `83%–100%`).
11. **Why did `rerank` score lower than `semantic` on paraphrased questions (`45%` vs `65%`)?**
    Our `ms-marco-MiniLM-L-6-v2` cross-encoder was trained on web search queries and sometimes preferred chunks with surface word overlap (e.g., index headings or illustrations) over statutory clauses written in formal legal phrasing.
12. **Why did you set `SEMANTIC_THRESHOLD = 0.4` after `0.5`?**
    `0.5` split paragraphs into slightly fragmented chunks (`1,936` chunks, avg `394.8` chars). Lowering to `0.4` yielded cohesive `418.9`-char chunks (`1,825` total), improving `rerank` Hit@1 (`66% → 72%`) and MRR (`0.713 → 0.747`).
13. **Why does `src/pipeline.py` fingerprint documents and config settings?**
    Re-embedding 3,500+ chunks on every Streamlit or MCP startup takes minutes on CPU; storing a fingerprint of document lengths, chunk settings, and `EMBED_MODEL` in `chunks_cache.json` makes repeat startups instant while still rebuilding automatically if anything changes.
14. **Why does the CI workflow install CPU-only PyTorch before `requirements.txt`?**
   Standard `pip install torch` on Linux pulls multi-gigabyte CUDA GPU wheels that waste CI minutes and disk space on CPU-only GitHub `ubuntu-latest` runners.
15. **Why is `temperature = 0.0` used in `src/generator.py`, and why is no `print()` allowed in `src/`?**
   `temperature = 0.0` keeps legal answer generation deterministic and strictly grounded in the retrieved context, and banning `print()` inside `src/` prevents accidental stdout writes from corrupting the MCP server's JSON-RPC `stdio` channel.
