"""Ask: the route a question took, every step of the trace, and the cited answer."""

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app import ui

t = ui.tokens()
pipe = ui.pipeline()

EXAMPLES = {
    "Database": ["What is the status of order 1023?", "How many orders has customer 5 placed?",
                 "What are our top 3 best-selling products?", "How many orders were placed in 2026?"],
    "Policy documents": ["What is your return policy?", "Do you deliver abroad?",
                         "My parcel came smashed, what now?", "Can I stack promo codes?"],
    "Both": ["Can I still return order 1023?", "Is order 1211 still under warranty?",
             "Can Rahul Patel cancel his last order?", "Order 1150 arrived broken, what are my options?"],
    "Edge cases": ["What is the meaning of life?", "Is order 9999 still under warranty?"],
}

st.title("Ask the store")
ui.lede("Questions about specific orders go to the database, general questions go to the policy "
        "documents, and questions that need both get a policy check on the order itself. Pick an "
        "example or type your own.")

if "query" not in st.session_state:
    st.session_state["query"] = "Can I still return order 1023?"


def use_example(key):
    st.session_state["query"] = st.session_state[key]
    st.session_state[key] = None


for group, questions in EXAMPLES.items():
    st.pills(group, questions, key=f"ex-{group}", on_change=use_example, args=(f"ex-{group}",))

query = st.text_input("Your question", key="query", placeholder="e.g. Can I still return order 1023?")
if not query.strip():
    st.stop()

r = pipe.answer(query)
color = t[r.route]

# ---------------------------------------------------------------------------
# Route map and answer
# ---------------------------------------------------------------------------

st.markdown(ui.route_map(r), unsafe_allow_html=True)
st.markdown(f'<div class="answer" style="--route:{color}">{ui.answer_html(r.answer)}</div>',
            unsafe_allow_html=True)
if r.fell_back:
    ui.note(f"The router was only {r.confidence:.0%} sure, so it searched both sources to be safe.")

# ---------------------------------------------------------------------------
# Trace
# ---------------------------------------------------------------------------

st.subheader("How it got there")
left, right = st.columns(2, gap="large")

with left:
    st.markdown("#### Router")
    probs = r.probabilities or {r.route: r.confidence}
    order = [k for k in ("sql", "vector", "hybrid") if k in probs]
    fig = go.Figure(go.Bar(
        x=[probs[k] for k in order], y=[ui.ROUTE_LABELS[k] for k in order], orientation="h",
        marker_color=[t[k] for k in order], marker_cornerradius=4,
        text=[f"{probs[k]:.0%}" for k in order], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1%}<extra></extra>",
    ))
    if r.routing_method != "rule_based":
        threshold = pipe.cfg.router.confidence_threshold
        fig.add_vline(x=threshold, line=dict(color=t["muted"], width=1, dash="dot"))
    ui.style(fig, height=170, legend=False)
    fig.update_layout(margin=dict(l=130, r=40, t=8, b=36))
    fig.update_xaxes(range=[0, 1.08], tickformat=".0%", title_text="Router confidence")
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(color=t["ink"], size=13))
    ui.show(fig, key="router-probs")
    ui.note(f"Method: {r.routing_method.replace('_', ' ')}. The dotted line is the confidence below "
            "which the router searches both sources.")

    st.markdown("#### Orders database")
    s = r.sql_result
    if s is None:
        ui.note("Not needed for this question.")
    else:
        intent = (s.intent or "none recognised").replace("_", " ")
        st.markdown(f"Intent: **{intent}**", unsafe_allow_html=True)
        if s.entities:
            st.markdown(ui.chips(f"{k.replace('_', ' ')}: {v}" for k, v in s.entities.items()),
                        unsafe_allow_html=True)
        if s.sql_used:
            st.code(s.sql_used, language="sql", wrap_lines=True)
            ui.note(f"Parameters {list(s.params)}. Ran read-only in the sandbox"
                    f"{', output capped' if s.truncated else ''}.")
        if s.error:
            st.error(s.error, icon=":material/block:")
        if s.rows:
            st.dataframe(pd.DataFrame(s.rows), hide_index=True, use_container_width=True,
                         height=min(38 + 35 * len(s.rows), 260))

with right:
    st.markdown("#### Policy documents")
    v = r.vector_result
    if v is None:
        ui.note("Not needed for this question.")
    else:
        added = r.expanded_query[len(query):].strip() if r.expanded_query.startswith(query) else ""
        if added:
            st.markdown(f"Searched for: {html.escape(query)} <span class='added'>+ {html.escape(added)}</span>",
                        unsafe_allow_html=True)
            ui.note("The highlighted words were added by query expansion, which maps everyday phrases "
                    "to the vocabulary the policies use.")
        if not v.docs:
            ui.note("No passage was relevant enough, so the answer says so instead of guessing.")
        top = max((d.score for d in v.docs), default=1) or 1
        for rank, d in enumerate(v.docs, 1):
            st.markdown(f"<span class='mono'>{rank}. {html.escape(d.chunk_id)}</span> "
                        f"&nbsp;<span class='note'>score {d.score:.3f}</span>", unsafe_allow_html=True)
            st.progress(min(d.score / top, 1.0))
            st.caption(d.text)

    st.markdown("#### Policy check")
    verdict = r.policy_verdict
    if verdict is None:
        ui.note("Only runs when a question is about a specific order and a policy.")
    else:
        word = {True: "Allowed", False: "Not allowed", None: "Does not apply"}[verdict.allowed]
        st.markdown(f"**{verdict.topic.title()}: {word}.** {html.escape(verdict.headline)}")
        for reason in verdict.reasons:
            st.markdown(f"- {reason}")
        st.caption(f"Rule source: {verdict.citation}. Reference date: {pipe.sql_store.today.isoformat()}.")

# ---------------------------------------------------------------------------
# Timing and prompt
# ---------------------------------------------------------------------------

st.markdown("#### Time per step")
steps = [(k, v) for k, v in r.timings_ms.items() if k != "total"]
names = {"route": "Routing", "sql": "Database", "retrieval": "Retrieval", "generate": "Answer"}
fig = go.Figure()
palette = [t["muted"], t["sql"], t["vector"], t["hybrid"]]
for (k, ms), c in zip(steps, palette):
    fig.add_trace(go.Bar(x=[ms], y=[""], orientation="h", name=f"{names.get(k, k)} ({ms:.1f} ms)",
                         marker_color=c, hovertemplate=f"{names.get(k, k)}: %{{x:.2f}} ms<extra></extra>"))
ui.style(fig, height=130)
fig.update_layout(barmode="stack", margin=dict(l=8, r=8, t=40, b=36), legend_traceorder="normal")
fig.update_xaxes(title_text="Milliseconds")
fig.update_yaxes(visible=False)
ui.show(fig, key="timings")

with st.expander("Prompt that an LLM would receive"):
    st.code(r.prompt_text, language="text", wrap_lines=True)
    ui.note("With an OpenAI-compatible model configured (python main.py --llm openai), this prompt is "
            "sent to the model. The default answers are written offline from the retrieved facts.")
