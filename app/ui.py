"""
ui.py
Shared pieces for the dashboard: colour tokens, page styling, chart helpers,
the cached pipeline, and the route map drawn at the top of every answer.
"""

import html
import os
import re
from typing import Dict, Optional

import plotly.graph_objects as go
import streamlit as st

from src.config import get_config
from src.generate_sample_data import generate_all
from src.rag_pipeline import RAGPipeline, RAGResponse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FONT = "'Bricolage Grotesque', 'Helvetica Neue', Arial, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, monospace"

ROUTE_LABELS = {"sql": "Database", "vector": "Policy documents", "hybrid": "Both"}

TOKENS = {
    "light": dict(paper="#F4F6F8", panel="#E8ECF1", ink="#1B2430", muted="#5B6675", rule="#CBD3DC",
                  sql="#4F6BC0", vector="#C9862C", hybrid="#0B7F62", bad="#B42318",
                  grid="rgba(27,36,48,0.09)", tint="rgba(11,127,98,0.10)"),
    "dark": dict(paper="#12161C", panel="#1B2129", ink="#E4E8EE", muted="#98A2AF", rule="#2C343F",
                 sql="#6E90DA", vector="#C4782A", hybrid="#22A57A", bad="#F97066",
                 grid="rgba(228,232,238,0.09)", tint="rgba(34,165,122,0.14)"),
}


def mode() -> str:
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


def tokens() -> Dict:
    return TOKENS[mode()]


CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 3rem; }
h1 { font-size: 2.5rem !important; line-height: 1.08 !important; letter-spacing: -0.02em; max-width: 24ch; }
h2, h3, h4 { letter-spacing: -0.01em; }
.lede { font-size: 1.1rem; line-height: 1.55; max-width: 68ch; opacity: .86; margin: .2rem 0 .8rem; }
.note { font-size: .92rem; line-height: 1.5; max-width: 72ch; opacity: .75; }
.answer { font-size: 1.18rem; line-height: 1.6; max-width: 74ch; padding: .2rem 0 .4rem 1rem;
          border-left: 3px solid var(--route); margin: .4rem 0 1rem; }
.answer ul { margin: .4rem 0 0 1.1rem; padding: 0; }
.answer li { margin: .15rem 0; font-size: 1.02rem; }
.cite { font-family: var(--mono); font-size: .78em; padding: .05em .45em; border-radius: .3rem;
        border: 1px solid var(--rule); white-space: nowrap; vertical-align: .08em; }
.chip { display: inline-block; font-family: var(--mono); font-size: .82rem; padding: .1rem .5rem;
        margin: 0 .35rem .35rem 0; border-radius: .3rem; border: 1px solid var(--rule); }
.added { font-family: var(--mono); font-size: .9rem; padding: .05em .35em; border-radius: .25rem;
         background: var(--tint); }
.mono { font-family: var(--mono); font-size: .9em; }
.verdict-yes, .verdict-no, .verdict-na { font-weight: 650; }
.layer { padding: .35rem 0 .35rem .8rem; border-left: 2px solid var(--rule); margin: .1rem 0; opacity: .6; }
.layer.hit { border-left-color: var(--bad); opacity: 1; }
.layer.pass { border-left-color: var(--ok); opacity: 1; }
@media (prefers-reduced-motion: no-preference) {
  .routemap .lit { stroke-dasharray: 600; stroke-dashoffset: 600; animation: draw .9s ease-out forwards; }
  .routemap .lit.d2 { animation-delay: .25s; }
  .routemap .lit.d3 { animation-delay: .5s; }
  @keyframes draw { to { stroke-dashoffset: 0; } }
}
@media (max-width: 640px) { h1 { font-size: 1.9rem !important; } .answer { font-size: 1.05rem; } }
</style>
"""


def inject_css() -> None:
    t = tokens()
    variables = (f"<style>:root {{ --route: {t['hybrid']}; --rule: {t['rule']}; --tint: {t['tint']}; "
                 f"--bad: {t['bad']}; --ok: {t['hybrid']}; --mono: {MONO}; }}</style>")
    st.html(variables + CSS)


def lede(text: str) -> None:
    st.markdown(f'<p class="lede">{text}</p>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<p class="note">{text}</p>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def data_dir() -> str:
    path = os.environ.get("RAG_DATA_DIR", os.path.join(ROOT, "data"))
    if not (os.path.exists(os.path.join(path, "company.db"))
            and os.path.exists(os.path.join(path, "labeled_queries.json"))):
        generate_all(data_dir=path, verbose=False)
    return path


@st.cache_resource(show_spinner="Training the router and indexing the policy documents...")
def get_pipeline(classifier: str, retriever: str, expansion: bool, answers: str) -> RAGPipeline:
    cfg = get_config(data_dir=data_dir(), output_dir=os.path.join(ROOT, "outputs"))
    cfg.router.classifier = classifier
    cfg.vector.retriever = retriever
    cfg.vector.query_expansion = expansion
    cfg.llm.provider = answers
    return RAGPipeline.build(cfg)


def pipeline() -> RAGPipeline:
    s = st.session_state
    return get_pipeline(s.get("classifier", "entity_aware"), s.get("retriever", "hybrid"),
                        s.get("expansion", True), s.get("answers", "grounded"))


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def answer_html(answer: str) -> str:
    """Escape the answer, turn [source] markers into citation chips and '- ' lines into a list."""
    lines, items, out = answer.split("\n"), [], []

    def fmt(text: str) -> str:
        text = html.escape(text)
        return re.sub(r"\[([^\]]+)\]", r'<span class="cite">\1</span>', text)

    for line in lines:
        if re.match(r"^\s*(?:- |\d+\. )", line):
            item = re.sub(r"^\s*(?:- |\d+\. )", "", line)
            items.append(f"<li>{fmt(item)}</li>")
            continue
        if items:
            out.append(f"<ul>{''.join(items)}</ul>")
            items = []
        if line.strip():
            out.append(f"<p style='margin:.2rem 0'>{fmt(line)}</p>")
    if items:
        out.append(f"<ul>{''.join(items)}</ul>")
    return "".join(out)


def chips(values) -> str:
    return "".join(f'<span class="chip">{html.escape(str(v))}</span>' for v in values)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def style(fig: go.Figure, height: int = 320, legend: bool = True) -> go.Figure:
    t = tokens()
    fig.update_layout(
        height=height, margin=dict(l=64, r=16, t=40 if legend else 16, b=48),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=13, color=t["ink"]),
        hoverlabel=dict(font=dict(family=FONT, size=13), bgcolor=t["paper"], bordercolor=t["rule"],
                        font_color=t["ink"]),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=t["ink"]), bgcolor="rgba(0,0,0,0)"),
        bargap=0.3, bargroupgap=0.08,
    )
    axis = dict(gridcolor=t["grid"], zeroline=False, linecolor=t["rule"],
                tickfont=dict(color=t["muted"]), title_font=dict(color=t["muted"], size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show(fig: go.Figure, key: Optional[str] = None):
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Route map: the signal box at the top of every answer
# ---------------------------------------------------------------------------

def _node(x, y, w, h, title, detail, lit, color, t):
    stroke = color if lit else t["rule"]
    fill = t["paper"]
    weight = "650" if lit else "500"
    opacity = "1" if lit else ".55"
    detail_svg = "".join(
        f'<text x="{x + w / 2}" y="{y + 40 + 15 * i}" text-anchor="middle" font-size="12.5" '
        f'fill="{t["muted"]}" font-family="{MONO}">{html.escape(line)}</text>'
        for i, line in enumerate(detail[:2])
    )
    return (f'<g opacity="{opacity}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{2.5 if lit else 1.5}"/>'
            f'<text x="{x + w / 2}" y="{y + 23}" text-anchor="middle" font-size="15" font-weight="{weight}" '
            f'fill="{t["ink"]}" font-family="{FONT}">{html.escape(title)}</text>{detail_svg}</g>')


def _edge(d, lit, color, t, delay=""):
    if lit:
        return (f'<path class="lit {delay}" d="{d}" fill="none" stroke="{color}" stroke-width="3.5" '
                f'stroke-linecap="round" stroke-linejoin="round"/>')
    return (f'<path d="{d}" fill="none" stroke="{t["rule"]}" stroke-width="1.6" stroke-dasharray="4 5" '
            f'stroke-linecap="round"/>')


def route_map(r: RAGResponse) -> str:
    """Inline SVG of the pipeline with the path this question took lit up."""
    t = tokens()
    color = t[r.route]
    use_sql, use_docs = r.route in ("sql", "hybrid"), r.route in ("vector", "hybrid")
    use_policy = r.policy_verdict is not None
    ms = r.timings_ms

    sql_detail = []
    if r.sql_result is not None:
        sql_detail = [(r.sql_result.intent or "no intent").replace("_", " "),
                      f"{len(r.sql_result.rows)} row{'s' * (len(r.sql_result.rows) != 1)}, "
                      f"{ms.get('sql', 0):.1f} ms"]
    doc_detail = []
    if r.vector_result is not None:
        n = len(r.vector_result.docs)
        doc_detail = [f"{n} passage{'s' * (n != 1)}", f"{ms.get('retrieval', 0):.1f} ms"]
    policy_detail = []
    if use_policy:
        v = r.policy_verdict
        policy_detail = [v.topic, {True: "allowed", False: "not allowed", None: "n/a"}[v.allowed]]
    route_detail = [ROUTE_LABELS[r.route].lower(), f"{r.confidence:.0%} sure"]
    n_cites = len(r.citations)
    answer_detail = ["abstained" if r.abstained else f"{n_cites} source{'s' * (n_cites != 1)}",
                     f"{ms.get('total', 0):.1f} ms total"]

    W, H = 1000, 250
    nodes = [
        _node(10, 95, 150, 70, "Question", ["", ""], True, color, t),
        _node(215, 95, 150, 70, "Router", route_detail, True, color, t),
        _node(430, 15, 175, 70, "Orders database", sql_detail or ["not needed"], use_sql, t["sql"], t),
        _node(430, 170, 175, 70, "Policy documents", doc_detail or ["not needed"], use_docs, t["vector"], t),
        _node(660, 95, 150, 70, "Policy check", policy_detail or ["not needed"], use_policy, t["hybrid"], t),
        _node(860, 95, 130, 70, "Answer", answer_detail, True, color, t),
    ]
    edges = [
        _edge("M160 130 L215 130", True, color, t),
        _edge("M365 130 C400 130 395 50 430 50", use_sql, t["sql"], t, "d2"),
        _edge("M365 130 C400 130 395 205 430 205", use_docs, t["vector"], t, "d2"),
        _edge("M605 50 C640 50 630 130 660 130", use_sql and use_policy, t["hybrid"], t, "d3"),
        _edge("M605 205 C640 205 630 130 660 130", use_docs and use_policy, t["hybrid"], t, "d3"),
        _edge("M810 130 L860 130", use_policy, t["hybrid"], t, "d3"),
        # Direct paths skip the policy check by going round it, above and below
        _edge("M605 50 L880 50 C915 50 925 60 925 95", use_sql and not use_policy, t["sql"], t, "d3"),
        _edge("M605 205 L880 205 C915 205 925 195 925 165", use_docs and not use_policy, t["vector"], t, "d3"),
    ]
    title = f"Route taken: {ROUTE_LABELS[r.route]}"
    return (f'<svg class="routemap" viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{title}" '
            f'xmlns="http://www.w3.org/2000/svg" style="max-width:{W}px;display:block">'
            f'<title>{title}</title>{"".join(edges)}{"".join(nodes)}</svg>')
