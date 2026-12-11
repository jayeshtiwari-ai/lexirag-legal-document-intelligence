# Streamlit demo app for interactive search, 4-method comparison, and benchmark reporting.
# Exposes the cached LexiRAG retrieval pipeline in a clean browser interface.

import os
import sys
from pathlib import Path
import streamlit as st

# Streamlit adds only app/ to sys.path, so add the project root for "from src import ..." imports.
sys.path.append(str(Path(__file__).resolve().parent.parent))

from app.situation_tab import render_situation_tab
from app.tabs import render_benchmark_tab, render_compare_tab, render_search_tab
from src.config import CANDIDATES, CHUNK_SIZE, PROJECT_ROOT
from src.pipeline import build_pipeline

st.set_page_config(page_title="RAG Lab", layout="wide")


@st.cache_resource(show_spinner=False)
def load_pipeline():
    """Load and cache the retrieval pipeline once, stopping cleanly if data or index is missing."""
    try:
        with st.spinner("Loading retrieval pipeline and models..."):
            return build_pipeline(rebuild=False)
    except (FileNotFoundError, ValueError) as exc:
        st.error(
            f"Could not load documents or index ({exc}). "
            "Run `python -m scripts.prepare_docs` and `python -m src.pipeline --rebuild` first."
        )
        st.stop()


def _default_api_key():
    """Read GEMINI_API_KEY from the environment or git-ignored .env file without logging it."""
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if cleaned.startswith("GEMINI_API_KEY="):
            return cleaned.split("=", 1)[1].strip().strip("\"'")
    return ""


def render_sidebar(pipeline):
    """Display project summary, method descriptions, and corpus counts in the sidebar."""
    st.sidebar.title("RAG Lab")
    st.sidebar.markdown(
        f"- **simple**: fixed {CHUNK_SIZE}-char windows + dense search\n"
        "- **semantic**: topic-grouped sentence chunks + dense search\n"
        "- **hybrid**: semantic chunks + dense & BM25 via RRF\n"
        f"- **rerank**: hybrid top-{CANDIDATES} + cross-encoder reranking"
    )
    num_docs = len({chunk["source"] for chunk in pipeline["chunks"]["simple"]})
    num_simple = len(pipeline["chunks"]["simple"])
    num_semantic = len(pipeline["chunks"]["semantic"])
    st.sidebar.write(f"**Documents:** {num_docs}")
    st.sidebar.write(f"**Chunks:** {num_simple} simple / {num_semantic} semantic")
    # Keep any server .env / environment key strictly on the backend; never send it to the browser.
    server_key = _default_api_key()
    if server_key:
        st.sidebar.success("Gemini API: configured on server")
        return server_key
    return st.sidebar.text_input("Gemini API key (optional)", value="", type="password")


def main():
    """Initialize the cached pipeline, sidebar, and the three demo tabs."""
    pipeline = load_pipeline()
    api_key = render_sidebar(pipeline)
    st.title("RAG Lab — Legal Document Retrieval")

    tab_search, tab_compare, tab_bench, tab_situation = st.tabs(
        ["Search", "Compare methods", "Benchmark results", "My situation"]
    )
    with tab_search:
        render_search_tab(pipeline, api_key)
    with tab_compare:
        render_compare_tab(pipeline)
    with tab_bench:
        render_benchmark_tab()
    with tab_situation:
        render_situation_tab(pipeline, api_key)


if __name__ == "__main__":
    main()
