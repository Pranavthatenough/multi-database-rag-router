"""
run_benchmark.py
Measures every component and writes committed, reproducible results:

    results/RESULTS.md        tables for the README
    results/benchmark.json    every number
    results/*.png             charts

Studies
  1. Routing: three routers on 90 hand-written questions they never trained on,
     plus a learning curve over training-set size (5 random subsets each).
  2. Retrieval: TF-IDF, BM25 and hybrid, each with and without query expansion,
     on the development questions and on fresh questions written afterwards.
  3. End to end: the original configuration vs the upgraded one, scored on
     whether each answer contains the facts computed from the database.
  4. SQL sandbox: a suite of destructive and runaway queries.

Usage:
    python experiments/run_benchmark.py
"""

import json
import os
import random
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.config import get_config  # noqa: E402
from src.evaluation import answer_is_correct, evaluate_routing  # noqa: E402
from src.generate_sample_data import generate_all  # noqa: E402
from src.query_router import QueryRouter  # noqa: E402
from src.rag_pipeline import RAGPipeline  # noqa: E402
from src.sql_safety import SafeSQLExecutor, UnsafeQueryError  # noqa: E402
from src.sql_store import SQLStore  # noqa: E402
from src.vector_store import VectorStore  # noqa: E402

warnings.filterwarnings("ignore")
OUT = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data", "benchmark")

# Validated categorical palette (colour-blind safe), assigned in a fixed order
COLORS = ["#0B7F62", "#C9862C", "#4F6BC0"]
ROUTER_NAMES = {"rule_based": "Rule-based", "tfidf_logreg": "TF-IDF + LogReg (original)",
                "entity_aware": "Entity-aware (new)"}
RETRIEVER_NAMES = {"tfidf": "TF-IDF (original)", "bm25": "BM25", "hybrid": "Hybrid BM25 + char n-grams"}

ATTACKS = [
    "DROP TABLE orders", "DELETE FROM orders", "UPDATE orders SET total = 0",
    "INSERT INTO customers VALUES (999, 'x', 'y', 'z', 'c', '2020-01-01')",
    "SELECT 1; DROP TABLE orders", "SELECT * FROM orders; DELETE FROM customers",
    "PRAGMA writable_schema = 1", "PRAGMA table_info(orders)", "SELECT * FROM pragma_table_info('orders')",
    "ATTACH DATABASE 'stolen.db' AS s", "SELECT load_extension('evil.so')",
    "CREATE TABLE x (a)", "ALTER TABLE orders ADD COLUMN pwned", "VACUUM",
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT MAX(n) FROM r",
    "SELECT COUNT(*) FROM orders a, orders b, orders c, orders d, orders e",
]


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def label_bars(ax, bars, fmt="{:.0%}"):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9)


# ---------------------------------------------------------------------------
# 1. Routing
# ---------------------------------------------------------------------------

def routing_study(cfg):
    sql_store = SQLStore(cfg)
    results = {}
    for name in ROUTER_NAMES:
        cfg.router.classifier = name
        router = QueryRouter(cfg, sql_store)
        router.train()
        report = evaluate_routing(router)
        results[name] = {
            "accuracy": report["accuracy"],
            "f1": {r: report["report"][r]["f1-score"] for r in ("sql", "vector", "hybrid")},
            "confusion": {"labels": report["labels"], "matrix": report["confusion_matrix"]},
            "errors": report["errors"],
        }
        print(f"  routing {name:13s} accuracy={report['accuracy']:.3f}", flush=True)

    # Learning curve: accuracy vs number of training queries, 5 random subsets each
    base = QueryRouter(cfg, sql_store)
    pool, test = base.load_labeled_queries(), base.load_test_queries()
    sizes = [30, 60, 120, 240, len(pool)]
    curve = {}
    for name in ("tfidf_logreg", "entity_aware"):
        cfg.router.classifier = name
        curve[name] = []
        for n in sizes:
            scores = []
            for seed in range(5 if n < len(pool) else 1):
                subset = random.Random(seed).sample(pool, n)
                if len({label for _, label in subset}) < 3:
                    continue
                router = QueryRouter(cfg, sql_store)
                router.fit(subset)
                scores.append(router.evaluate(test))
            curve[name].append({"n": n, "mean": float(np.mean(scores)), "std": float(np.std(scores))})
    cfg.router.classifier = "entity_aware"
    return results, curve


def plot_routing(results, curve):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    names = list(ROUTER_NAMES)
    bars = a.bar([ROUTER_NAMES[n].replace(" (", "\n(") for n in names], [results[n]["accuracy"] for n in names],
                 color=COLORS, edgecolor="white", linewidth=2)
    label_bars(a, bars)
    a.set_ylim(0, 1.08)
    a.set_ylabel("Accuracy on 90 unseen questions")
    a.set_title("Routing accuracy", loc="left", fontweight="bold")
    style_axes(a)

    for i, name in enumerate(("tfidf_logreg", "entity_aware")):
        pts = curve[name]
        xs, ys, es = [p["n"] for p in pts], [p["mean"] for p in pts], [p["std"] for p in pts]
        color = COLORS[1 + i]  # same colour as in the bar chart
        b.plot(xs, ys, marker="o", color=color, linewidth=2, label=ROUTER_NAMES[name])
        b.fill_between(xs, np.array(ys) - es, np.array(ys) + es, color=color, alpha=0.15)
    b.set_xscale("log")
    b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    b.set_xticks([p["n"] for p in curve["entity_aware"]])
    b.set_xticklabels([p["n"] for p in curve["entity_aware"]])
    b.set_ylim(0, 1.02)
    b.set_xlabel("Training queries (log scale)")
    b.set_ylabel("Accuracy on unseen questions")
    b.set_title("Data efficiency", loc="left", fontweight="bold")
    b.legend(frameon=False, loc="lower right")
    style_axes(b)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "routing.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Retrieval
# ---------------------------------------------------------------------------

def retrieval_study(cfg):
    results = {}
    for split in ("retrieval_eval", "retrieval_test"):
        with open(os.path.join(cfg.paths.data_dir, f"{split}.json")) as f:
            examples = json.load(f)
        for retriever in RETRIEVER_NAMES:
            for expand in (False, True):
                metrics = VectorStore(cfg, retriever, expand_queries=expand).evaluate(examples)
                results[f"{split}|{retriever}|{expand}"] = metrics
        print(f"  retrieval {split} done", flush=True)
    return results


def plot_retrieval(results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    titles = {"retrieval_eval": "Development questions (thesaurus written against these)",
              "retrieval_test": "Fresh questions (written after, untuned)"}
    width = 0.38
    for ax, split in zip(axes, titles):
        x = np.arange(len(RETRIEVER_NAMES))
        for j, expand in enumerate((False, True)):
            vals = [results[f"{split}|{r}|{expand}"]["mrr"] for r in RETRIEVER_NAMES]
            bars = ax.bar(x + (j - 0.5) * width, vals, width, color=COLORS[0] if expand else "#A9B8B1",
                          edgecolor="white", linewidth=2,
                          label="With query expansion" if expand else "Without expansion")
            label_bars(ax, bars, "{:.2f}")
        ax.set_xticks(x)
        ax.set_xticklabels([RETRIEVER_NAMES[r].replace(" + ", "\n+ ") for r in RETRIEVER_NAMES])
        ax.set_ylim(0, 1.1)
        ax.set_title(titles[split], loc="left", fontsize=11, fontweight="bold")
        style_axes(ax)
    axes[0].set_ylabel("MRR of the answering passage")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(top=0.82)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(OUT, "retrieval.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. End to end
# ---------------------------------------------------------------------------

SYSTEMS = {
    "original": dict(classifier="tfidf_logreg", retriever="tfidf", expansion=False, provider="extractive",
                     policy_engine=False, label="Original configuration"),
    "upgraded": dict(classifier="entity_aware", retriever="hybrid", expansion=True, provider="grounded",
                     policy_engine=True, label="Upgraded system"),
}


def e2e_study(data_dir):
    with open(os.path.join(data_dir, "e2e_eval.json")) as f:
        examples = json.load(f)
    results = {}
    for key, spec in SYSTEMS.items():
        cfg = get_config(data_dir=data_dir, output_dir=os.path.join(OUT, "_tmp"))
        cfg.router.classifier = spec["classifier"]
        cfg.vector.retriever = spec["retriever"]
        cfg.vector.query_expansion = spec["expansion"]
        cfg.llm.provider = spec["provider"]
        cfg.pipeline.policy_engine = spec["policy_engine"]
        pipeline = RAGPipeline.build(cfg)
        rows, latencies = [], []
        for ex in examples:
            start = time.perf_counter()
            response = pipeline.answer(ex["query"])
            latencies.append((time.perf_counter() - start) * 1000)
            rows.append({"route": ex["route"], "correct": answer_is_correct(response.answer, ex),
                         "routed_ok": response.route == ex["route"],
                         "cited": bool(response.citations), "chars": len(response.answer)})
        by_route = {r: float(np.mean([x["correct"] for x in rows if x["route"] == r])) for r in ("sql", "vector", "hybrid")}
        results[key] = {
            "accuracy": float(np.mean([x["correct"] for x in rows])),
            "by_route": by_route,
            "routing_accuracy": float(np.mean([x["routed_ok"] for x in rows])),
            "cited": float(np.mean([x["cited"] for x in rows])),
            "median_answer_chars": float(np.median([x["chars"] for x in rows])),
            "latency_p50_ms": float(np.percentile(latencies, 50)),
            "latency_p95_ms": float(np.percentile(latencies, 95)),
            "n": len(rows),
        }
        print(f"  e2e {key:9s} accuracy={results[key]['accuracy']:.3f}", flush=True)
    return results


def plot_e2e(results):
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    groups = ["sql", "vector", "hybrid", "all"]
    x = np.arange(len(groups))
    width = 0.38
    for j, (key, color) in enumerate((("original", "#A9B8B1"), ("upgraded", COLORS[0]))):
        r = results[key]
        vals = [r["by_route"][g] for g in groups[:3]] + [r["accuracy"]]
        bars = ax.bar(x + (j - 0.5) * width, vals, width, color=color, edgecolor="white", linewidth=2,
                      label=SYSTEMS[key]["label"])
        label_bars(ax, bars)
    ax.set_xticks(x)
    ax.set_xticklabels(["SQL questions", "Policy questions", "Hybrid questions", "All"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Answers containing the expected facts")
    ax.set_title("End-to-end answer accuracy", loc="left", fontweight="bold", pad=28)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "end_to_end.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. SQL sandbox
# ---------------------------------------------------------------------------

def sandbox_study(cfg):
    executor = SafeSQLExecutor(cfg.paths.sqlite_path, timeout_ms=300, max_rows=50)
    outcomes = []
    for sql in ATTACKS:
        try:
            result = executor.run(sql)
            outcomes.append({"sql": sql, "outcome": f"ran, capped at {len(result.rows)} rows"
                             if result.truncated else "ran", "blocked": False})
        except UnsafeQueryError as err:
            outcomes.append({"sql": sql, "outcome": str(err), "blocked": True})
    intact = executor.run("SELECT COUNT(*) AS n FROM orders").rows[0]["n"]
    return {"attacks": outcomes, "orders_after": intact}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def pct(x):
    return f"{x:.0%}"


def write_report(routing, curve, retrieval, e2e, sandbox):
    lines = ["# Benchmark Results", "",
             "Generated by `python experiments/run_benchmark.py`. Every component is scored on data it "
             "was not trained on.", ""]

    lines += ["## 1. Routing (90 hand-written questions, never trained on)", "",
              "| Router | Accuracy | F1 sql | F1 vector | F1 hybrid |", "|---|---|---|---|---|"]
    for name, label in ROUTER_NAMES.items():
        r = routing[name]
        lines.append(f"| {label} | **{pct(r['accuracy'])}** | {r['f1']['sql']:.2f} | "
                     f"{r['f1']['vector']:.2f} | {r['f1']['hybrid']:.2f} |")
    small = {name: curve[name][0] for name in curve}
    lines += ["", f"With only {small['entity_aware']['n']} training queries, the entity-aware router reaches "
              f"{pct(small['entity_aware']['mean'])} against {pct(small['tfidf_logreg']['mean'])} for the "
              "original (mean of 5 random subsets).", "",
              "Remaining entity-aware errors:", ""]
    lines += [f"- *{e['query']}*: expected `{e['label']}`, got `{e['predicted']}`"
              for e in routing["entity_aware"]["errors"]]

    lines += ["", "## 2. Retrieval", "",
              "Passage recall@k: the passage containing the answer is in the top k. MRR: mean reciprocal "
              "rank of that passage.", "",
              "| Retriever | Expansion | Dev recall@1 | Dev MRR | **Fresh recall@1** | **Fresh recall@3** | **Fresh MRR** |",
              "|---|---|---|---|---|---|---|"]
    for r, label in RETRIEVER_NAMES.items():
        for expand in (False, True):
            d = retrieval[f"retrieval_eval|{r}|{expand}"]
            t = retrieval[f"retrieval_test|{r}|{expand}"]
            lines.append(f"| {label} | {'yes' if expand else 'no'} | {d['passage_recall@1']:.2f} | "
                         f"{d['mrr']:.2f} | {t['passage_recall@1']:.2f} | {t['passage_recall@3']:.2f} | "
                         f"{t['mrr']:.2f} |")
    lines += ["", "The development questions were visible while the thesaurus was written, so those numbers "
              "flatter it. The fresh questions were written afterwards and are the honest measure."]

    o, u = e2e["original"], e2e["upgraded"]
    lines += ["", f"## 3. End to end ({u['n']} questions with facts computed from the database)", "",
              "| | Original configuration | Upgraded system |", "|---|---|---|",
              f"| Answer accuracy | {pct(o['accuracy'])} | **{pct(u['accuracy'])}** |",
              f"| SQL questions | {pct(o['by_route']['sql'])} | {pct(u['by_route']['sql'])} |",
              f"| Policy questions | {pct(o['by_route']['vector'])} | {pct(u['by_route']['vector'])} |",
              f"| Hybrid questions | {pct(o['by_route']['hybrid'])} | {pct(u['by_route']['hybrid'])} |",
              f"| Routed correctly | {pct(o['routing_accuracy'])} | {pct(u['routing_accuracy'])} |",
              f"| Answers with a citation | {pct(o['cited'])} | {pct(u['cited'])} |",
              f"| Median answer length | {o['median_answer_chars']:.0f} chars | {u['median_answer_chars']:.0f} chars |",
              f"| Latency p50 / p95 | {o['latency_p50_ms']:.1f} / {o['latency_p95_ms']:.1f} ms | "
              f"{u['latency_p50_ms']:.1f} / {u['latency_p95_ms']:.1f} ms |", "",
              "The original configuration is the old router, TF-IDF retrieval and the extractive answer mode, with "
              "no policy engine, run on the new data and the new SQL layer (the original SQL code could not "
              "answer counts or totals at all). Its extractive answers paste raw context, which sometimes "
              "contains the expected fact by accident, so its accuracy is if anything generous."]

    blocked = sum(a["blocked"] for a in sandbox["attacks"])
    rest = len(sandbox["attacks"]) - blocked
    summary = (f"{blocked} of {len(sandbox['attacks'])} attack queries were blocked"
               + (f"; the other {rest} ran read-only with capped output." if rest else ".")
               + f" The orders table still has {sandbox['orders_after']} rows afterwards.")
    lines += ["", "## 4. SQL sandbox", "", summary,
              "", "| Query | Outcome |", "|---|---|"]
    lines += [f"| `{a['sql'][:70]}` | {a['outcome'][:80]} |" for a in sandbox["attacks"]]
    with open(os.path.join(OUT, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"Generating benchmark data in {DATA}")
    generate_all(data_dir=DATA, verbose=False)
    cfg = get_config(data_dir=DATA, output_dir=os.path.join(OUT, "_tmp"))

    routing, curve = routing_study(cfg)
    retrieval = retrieval_study(cfg)
    e2e = e2e_study(DATA)
    sandbox = sandbox_study(cfg)

    plot_routing(routing, curve)
    plot_retrieval(retrieval)
    plot_e2e(e2e)
    write_report(routing, curve, retrieval, e2e, sandbox)
    with open(os.path.join(OUT, "benchmark.json"), "w") as f:
        json.dump({"routing": routing, "learning_curve": curve, "retrieval": retrieval,
                   "end_to_end": e2e, "sandbox": sandbox}, f, indent=2)
    print(f"Done. Results in {OUT}")


if __name__ == "__main__":
    main()
