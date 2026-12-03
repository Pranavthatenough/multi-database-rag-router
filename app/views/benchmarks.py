"""Benchmarks: the committed results, explorable."""

import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui

t = ui.tokens()
path = os.path.join(ui.ROOT, "results", "benchmark.json")

st.title("Benchmarks")
if not os.path.exists(path):
    ui.lede("No benchmark yet. Run <code>python experiments/run_benchmark.py</code>, then reload.")
    st.stop()
with open(path) as f:
    bench = json.load(f)

ui.lede("From <code>experiments/run_benchmark.py</code>. Every component is scored on questions it was "
        "not trained or tuned on: hand-written routing questions, retrieval questions written after the "
        "thesaurus, and end-to-end answers checked against facts computed from the database.")

ROUTERS = {"rule_based": "Rule-based", "tfidf_logreg": "TF-IDF (original)", "entity_aware": "Entity-aware (new)"}
RETRIEVERS = {"tfidf": "TF-IDF (original)", "bm25": "BM25", "hybrid": "Hybrid"}
# Baselines are grey, the new router is the accent colour
SERIES = {"rule_based": t["rule"], "tfidf_logreg": t["muted"], "entity_aware": t["hybrid"]}

study = st.segmented_control("Study", ["Routing", "Retrieval", "End to end"], default="Routing",
                             required=True)

if study == "Routing":
    routing, curve = bench["routing"], bench["learning_curve"]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Accuracy on 90 unseen questions")
        names = list(ROUTERS)
        fig = go.Figure(go.Bar(
            x=[ROUTERS[n] for n in names], y=[routing[n]["accuracy"] for n in names],
            marker_color=[SERIES[n] for n in names], marker_cornerradius=4,
            text=[f"{routing[n]['accuracy']:.0%}" for n in names], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}: %{y:.1%}<extra></extra>",
        ))
        ui.style(fig, height=330, legend=False)
        fig.update_yaxes(range=[0, 1.1], tickformat=".0%")
        fig.update_xaxes(showgrid=False)
        ui.show(fig, key="routing-acc")
    with c2:
        st.markdown("#### Accuracy as training data grows")
        fig = go.Figure()
        for name in ("tfidf_logreg", "entity_aware"):
            c = SERIES[name]
            pts = curve[name]
            xs, ys, es = [p["n"] for p in pts], [p["mean"] for p in pts], [p["std"] for p in pts]
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=ROUTERS[name],
                                     line=dict(color=c, width=2), marker=dict(size=8),
                                     error_y=dict(type="data", array=es, color=c, thickness=1.2, width=4),
                                     hovertemplate="%{x} queries: %{y:.1%}<extra>" + ROUTERS[name] + "</extra>"))
        ui.style(fig, height=330)
        fig.update_xaxes(type="log", tickvals=[p["n"] for p in curve["entity_aware"]],
                         title_text="Training queries (log scale)")
        fig.update_yaxes(range=[0, 1.02], tickformat=".0%")
        ui.show(fig, key="curve")

    pick = st.segmented_control("Confusion matrix for", list(ROUTERS), format_func=ROUTERS.get,
                                default="entity_aware", required=True)
    cm = routing[pick]["confusion"]
    labels = [ui.ROUTE_LABELS[l] for l in cm["labels"]]
    z = np.array(cm["matrix"])
    fig = go.Figure(go.Heatmap(
        z=z, x=labels, y=labels, colorscale=[[0, t["panel"]], [1, t["hybrid"]]], showscale=False,
        text=z, texttemplate="%{text}", textfont=dict(size=15),
        hovertemplate="True: %{y}<br>Predicted: %{x}<br>%{z} questions<extra></extra>",
    ))
    ui.style(fig, height=300, legend=False)
    fig.update_layout(margin=dict(l=120, r=16, t=16, b=56))
    fig.update_xaxes(title_text="Predicted route", side="bottom", showgrid=False)
    fig.update_yaxes(title_text="True route", autorange="reversed", showgrid=False)
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        ui.show(fig, key=f"cm-{pick}")
    with right:
        errors = routing[pick]["errors"]
        st.markdown(f"#### {len(errors)} misrouted questions")
        st.dataframe(pd.DataFrame(errors).rename(columns={"query": "Question", "label": "Should be",
                                                          "predicted": "Went to"}),
                     hide_index=True, use_container_width=True, height=300)

elif study == "Retrieval":
    split = st.segmented_control(
        "Questions", ["retrieval_test", "retrieval_eval"], default="retrieval_test", required=True,
        format_func={"retrieval_test": "Fresh (written after the thesaurus)",
                     "retrieval_eval": "Development (thesaurus written against these)"}.get)
    metric = st.segmented_control("Score", ["mrr", "passage_recall@1", "passage_recall@3"], default="mrr",
                                  required=True,
                                  format_func={"mrr": "MRR", "passage_recall@1": "Recall@1",
                                               "passage_recall@3": "Recall@3"}.get)
    fig = go.Figure()
    for expand, c, name in ((False, t["rule"], "Without expansion"), (True, t["hybrid"], "With query expansion")):
        vals = [bench["retrieval"][f"{split}|{r}|{expand}"][metric] for r in RETRIEVERS]
        fig.add_trace(go.Bar(x=list(RETRIEVERS.values()), y=vals, name=name, marker_color=c,
                             marker_cornerradius=4, text=[f"{v:.2f}" for v in vals], textposition="outside",
                             cliponaxis=False, hovertemplate="%{x}: %{y:.3f}<extra>" + name + "</extra>"))
    ui.style(fig, height=380)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.1])
    fig.update_xaxes(showgrid=False)
    ui.show(fig, key=f"ret-{split}-{metric}")
    base = bench["retrieval"][f"retrieval_test|tfidf|False"]["mrr"]
    best = bench["retrieval"][f"retrieval_test|hybrid|True"]["mrr"]
    ui.note(f"On the fresh questions, MRR rises from {base:.2f} with the original TF-IDF to {best:.2f} with "
            "hybrid retrieval and query expansion. The development scores are higher because the thesaurus "
            "was written while looking at those questions.")

else:
    e2e = bench["end_to_end"]
    groups = [("sql", "Database questions"), ("vector", "Policy questions"), ("hybrid", "Both"), ("all", "All")]
    fig = go.Figure()
    for key, c, name in (("original", t["rule"], "Original configuration"), ("upgraded", t["hybrid"], "Upgraded system")):
        vals = [e2e[key]["by_route"][g] if g != "all" else e2e[key]["accuracy"] for g, _ in groups]
        fig.add_trace(go.Bar(x=[label for _, label in groups], y=vals, name=name, marker_color=c,
                             marker_cornerradius=4, text=[f"{v:.0%}" for v in vals], textposition="outside",
                             cliponaxis=False, hovertemplate="%{x}: %{y:.0%}<extra>" + name + "</extra>"))
    ui.style(fig, height=380)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 1.12], tickformat=".0%", title_text="Answers containing the expected facts")
    fig.update_xaxes(showgrid=False)
    ui.show(fig, key="e2e")
    o, u = e2e["original"], e2e["upgraded"]
    rows = [
        ("Answer accuracy", f"{o['accuracy']:.0%}", f"{u['accuracy']:.0%}"),
        ("Routed correctly", f"{o['routing_accuracy']:.0%}", f"{u['routing_accuracy']:.0%}"),
        ("Answers with a citation", f"{o['cited']:.0%}", f"{u['cited']:.0%}"),
        ("Median answer length", f"{o['median_answer_chars']:.0f} characters", f"{u['median_answer_chars']:.0f} characters"),
        ("Latency (median)", f"{o['latency_p50_ms']:.1f} ms", f"{u['latency_p50_ms']:.1f} ms"),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["", "Original configuration", "Upgraded system"]),
                 hide_index=True, use_container_width=False)
    ui.note("The original configuration uses the old router, TF-IDF retrieval and raw-context answers with no "
            "policy engine, run on the same data.")
