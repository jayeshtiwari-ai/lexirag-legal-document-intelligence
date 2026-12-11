# Renders the 'My situation' tab in the Streamlit demo app.
# Guides users safely with a privacy warning and displays grounded citations and supporting chunks.

import streamlit as st

from src.situation import analyze_situation, format_chunk_ref


def render_situation_tab(pipeline, api_key=""):
    """Render the My situation input, privacy warning, generated guidance, and supporting chunks."""
    st.subheader("My situation")
    st.warning(
        "Privacy warning: Do not enter names, phone numbers, email addresses, ID numbers, "
        "or other sensitive details. Your description is sent to the Gemini API and is never saved or logged."
    )

    has_key = bool(api_key and api_key.strip())
    if not has_key:
        st.info("Enter your Gemini API key in the sidebar (or set GEMINI_API_KEY in .env) to use this mode.")

    situation_text = st.text_area(
        "Describe your situation in plain language",
        placeholder="Example: A company kept emailing me after I withdrew consent...",
        height=120,
        key="situation_input",
    )

    if st.button("Analyze situation", type="primary", key="situation_analyze"):
        if not has_key:
            st.error("Missing Gemini API key. Add GEMINI_API_KEY to .env or paste it in the sidebar.")
            return
        if not situation_text or not situation_text.strip():
            st.warning("Please describe your situation before clicking Analyze.")
            return

        with st.spinner("Rewriting queries, searching documents, and drafting grounded guidance..."):
            try:
                outcome = analyze_situation(pipeline, situation_text, api_key)
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
                return

        st.caption("Anonymized legal search queries used: " + " | ".join(f"`{q}`" for q in outcome["queries"]))
        st.markdown(outcome["answer"])

        st.markdown("### Supporting document chunks")
        for chunk in outcome["chunks"]:
            ref = format_chunk_ref(chunk)
            with st.expander(f"{ref} (rerank score={chunk['score']})"):
                st.write(chunk["text"])
