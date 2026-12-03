"""
dashboard.py
Interactive dashboard for the Multi-Database RAG Router.

    streamlit run app/dashboard.py

Pages (app/views/):
  Ask          ask a question and see the route it took, every SQL query,
               retrieved passage and policy check, and the cited answer
  Benchmarks   the committed benchmark, explorable
  SQL sandbox  try to break the database and see which safety layer stops you
"""

import os
import sys

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import ui  # noqa: E402
from src.vector_store import RETRIEVERS  # noqa: E402

st.set_page_config(page_title="RAG Router", page_icon=":material/alt_route:", layout="wide",
                   initial_sidebar_state="collapsed")
ui.inject_css()

with st.sidebar:
    st.markdown("### Pipeline settings")
    st.radio("Router", ["entity_aware", "tfidf_logreg", "rule_based"], key="classifier",
             format_func={"entity_aware": "Entity-aware (new)", "tfidf_logreg": "TF-IDF (original)",
                          "rule_based": "Rule-based"}.get)
    try:
        import sentence_transformers  # noqa: F401
        retrievers = list(RETRIEVERS)
    except ImportError:
        retrievers = [r for r in RETRIEVERS if r != "dense"]
    st.radio("Retriever", retrievers, key="retriever",
             format_func={"hybrid": "Hybrid (BM25 + char n-grams)", "bm25": "BM25",
                          "tfidf": "TF-IDF (original)", "dense": "Dense embeddings"}.get)
    st.toggle("Query expansion", value=True, key="expansion")
    st.radio("Answers", ["grounded", "extractive"], key="answers",
             format_func={"grounded": "Written, with citations", "extractive": "Raw context (original)"}.get)
    st.caption("Switch to the original settings to see the difference on the same question.")

pages = [
    st.Page("views/ask.py", title="Ask", icon=":material/alt_route:", default=True),
    st.Page("views/benchmarks.py", title="Benchmarks", icon=":material/leaderboard:"),
    st.Page("views/sandbox.py", title="SQL sandbox", icon=":material/shield:"),
]
st.navigation(pages, position="top").run()
