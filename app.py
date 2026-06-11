"""ArxivLens — Streamlit web UI.

Run with:
    streamlit run app.py

A simple two-panel interface:
  - Sidebar: search arXiv and index papers into the vector store.
  - Main:    ask questions and get cited, source-backed answers.
"""

import streamlit as st

from arxivlens import fetch as fetch_mod
from arxivlens import store, rag

st.set_page_config(page_title="ArxivLens", page_icon="🔬", layout="centered")

st.title("🔬 ArxivLens")
st.caption("Your local AI research assistant — cited answers from arXiv papers, fully offline.")

# --- Sidebar: fetch & index papers ---
with st.sidebar:
    st.header("📥 Index papers")
    topic = st.text_input("Topic", placeholder="e.g. diffusion models")
    max_results = st.slider("How many papers", 5, 50, 20)

    if st.button("Fetch & index", type="primary", use_container_width=True):
        if not topic.strip():
            st.warning("Enter a topic first.")
        else:
            with st.spinner(f'Fetching "{topic}" from arXiv...'):
                papers = fetch_mod.search(topic, max_results=max_results)
            with st.spinner(f"Indexing {len(papers)} papers..."):
                added = store.index_papers(papers)
            st.success(f"Indexed {added} chunks from {len(papers)} papers.")

    st.divider()
    st.metric("Chunks indexed", store.count())

# --- Main: ask questions ---
st.header("💬 Ask a question")

question = st.text_input(
    "Your question",
    placeholder="What are the latest advances in diffusion models?",
)

if st.button("Ask", type="primary"):
    if store.count() == 0:
        st.warning("No papers indexed yet — fetch some from the sidebar first.")
    elif not question.strip():
        st.warning("Type a question first.")
    else:
        with st.spinner("Retrieving papers and generating a cited answer..."):
            result = rag.answer(question)

        st.markdown("### Answer")
        st.markdown(result["answer"])

        if result["sources"]:
            st.markdown("### Sources")
            for s in result["sources"]:
                st.markdown(
                    f"- **[{s['title']}]({s['url']})** "
                    f"— {s['authors']} ({s['published']})"
                )
