# Renders the Search, Compare methods, and Benchmark results tabs for the Streamlit demo.
# Splitting tab renderers into this helper module keeps app/streamlit_app.py short and readable.

import json
import streamlit as st

from eval.metrics import chunk_has_evidence, first_hit_rank
from src.config import CANDIDATES, CHUNK_SIZE, METHODS, QUESTIONS_FILE, RESULTS_FOLDER, TOP_K
from src.generator import generate_answer
from src.pipeline import retrieve

SCORE_NOTES = {
    "simple": f"Score = cosine similarity (0 to 1, higher is closer) on fixed {CHUNK_SIZE}-char chunks.",
    "semantic": "Score = cosine similarity (0 to 1, higher is closer) on semantic chunks.",
    "hybrid": "Score = Reciprocal Rank Fusion (RRF) score combining dense and BM25 ranks.",
    "rerank": f"Score = cross-encoder relevance logit over top-{CANDIDATES} hybrid candidates (higher is better).",
}


def render_search_tab(pipeline, api_key=""):
    """Render single-method search controls, optional answer generation, and ranked results."""
    st.subheader("Search documents")
    method = st.selectbox("Retrieval method", METHODS, key="search_method")
    st.caption(SCORE_NOTES[method])
    query = st.text_input("Query", placeholder="Ask a legal question...", key="search_query")
    k = st.slider("Number of results (k)", min_value=1, max_value=10, value=TOP_K, key="search_k")
    has_key = bool(api_key and api_key.strip())
    generate = st.checkbox("Generate answer", disabled=not has_key, key="search_generate")
    if not has_key:
        st.caption("Hint: enter a Gemini API key in the sidebar (or set GEMINI_API_KEY) to enable answer generation.")

    if st.button("Search", type="primary"):
        if not query.strip():
            st.warning("Please enter a search query.")
            return
        results = retrieve(pipeline, method, query, k=k)
        if generate and has_key:
            with st.spinner("Generating cited answer..."):
                try:
                    answer = generate_answer(query, results, api_key)
                    st.markdown("### Generated Answer")
                    st.write(answer)
                except Exception as exc:
                    # Show the generation error cleanly without logging or exposing the API key.
                    st.error(f"Could not generate answer: {exc}")
        for rank, hit in enumerate(results, start=1):
            label = f"#{rank} | {hit['source']} | score={hit['score']}"
            with st.expander(label, expanded=(rank == 1)):
                st.write(hit["text"])


def _load_benchmark_questions():
    """Return benchmark questions from QUESTIONS_FILE or an empty list if unavailable."""
    if not QUESTIONS_FILE.exists():
        return []
    data = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def _render_compare_column(col, pipeline, method, query_text, chosen_q):
    """Render one method's HIT/MISS banner and top 3 results inside a Streamlit column."""
    with col:
        st.markdown(f"**{method}**")
        # Fetch TOP_K (5) results so HIT/MISS matches the benchmark definition, then show top 3.
        hits = retrieve(pipeline, method, query_text, k=TOP_K)
        if chosen_q is not None:
            hit_rank = first_hit_rank(hits, chosen_q)
            if hit_rank is not None:
                st.success(f"HIT at rank {hit_rank}")
            else:
                st.error(f"MISS in top {TOP_K}")

        for rank, hit in enumerate(hits[:3], start=1):
            st.markdown(f"**#{rank} {hit['source']}** (`{hit['score']}`)")
            if chosen_q is not None and chunk_has_evidence(hit, chosen_q):
                st.markdown(":green[**contains the answer**]")
            preview = hit["text"][:300] + ("..." if len(hit["text"]) > 300 else "")
            st.write(preview)
            with st.expander("Full text"):
                st.write(hit["text"])


def render_compare_tab(pipeline):
    """Render side-by-side 4-method comparison for benchmark or custom queries."""
    st.subheader("Compare all 4 methods")
    questions = _load_benchmark_questions()
    options = ["(type my own)"] + [f"Q{q['id']}: {q['question']}" for q in questions]
    choice = st.selectbox("Pick a question", options, key="compare_choice")

    chosen_q = None
    if choice == "(type my own)":
        query_text = st.text_input("Your question", key="compare_custom")
    else:
        chosen_q = questions[options.index(choice) - 1]
        query_text = chosen_q["question"]

    if st.button("Compare", type="primary"):
        if not query_text.strip():
            st.warning("Please enter a question to compare.")
            return
        cols = st.columns(len(METHODS))
        for col, method in zip(cols, METHODS):
            _render_compare_column(col, pipeline, method, query_text, chosen_q)


def render_benchmark_tab():
    """Display results/results.json table, Hit@5 bar chart, and per-method failure expanders."""
    st.subheader("50-Question Benchmark Results")
    results_path = RESULTS_FOLDER / "results.json"
    if not results_path.exists():
        st.info("No benchmark results found. Run `python -m eval.run_eval` first.")
        return

    report = json.loads(results_path.read_text(encoding="utf-8"))
    rows = []
    for method, m in report["metrics"].items():
        rows.append({
            "Method": method,
            "Hit@1 (%)": round(m["hit_at_1"] * 100, 1),
            "Hit@5 (%)": round(m["hit_at_5"] * 100, 1),
            "MRR": m["mrr"],
            "Avg latency (ms)": m["avg_latency_ms"],
            "Direct Hit@5 (%)": round(m["hit_at_5_direct"] * 100, 1),
            "Paraphrased Hit@5 (%)": round(m["hit_at_5_paraphrased"] * 100, 1),
            "Chunks": m["num_chunks"],
        })
    st.dataframe(rows, width="stretch", hide_index=True)
    st.bar_chart(rows, x="Method", y="Hit@5 (%)")

    for method in METHODS:
        fail_path = RESULTS_FOLDER / f"failures_{method}.json"
        failures = json.loads(fail_path.read_text(encoding="utf-8")) if fail_path.exists() else []
        with st.expander(f"Failed questions: {method} ({len(failures)})"):
            if not failures:
                st.write("No failed questions.")
            for item in failures:
                st.markdown(f"**Q{item['id']} ({item['type']})**: {item['question']}")
                st.caption(f"Expected `{item['expected_source']}` | Evidence: `{item['evidence']}`")
