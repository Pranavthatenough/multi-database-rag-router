"""
evaluation.py
Shared evaluation used by `main.py --mode eval` and the benchmark script.

Three questions, each measured on data the component was not trained on:
  routing     Does the router pick the right source for unseen, hand-written questions?
  retrieval   Is the passage that answers the question ranked near the top?
  end-to-end  Does the final answer contain the facts it should (computed from the database)?
"""

import json
import os
import time
from typing import Dict

from src.metrics import routing_report


def _load(data_dir: str, name: str):
    path = os.path.join(data_dir, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def evaluate_routing(router) -> Dict:
    examples = router.load_test_queries() or router.load_labeled_queries()
    predictions = router.predictions(examples)
    labels = [label for _, label in examples]
    report = routing_report(predictions, labels)
    report["accuracy"] = report["report"]["accuracy"]
    report["n"] = len(examples)
    report["errors"] = [{"query": q, "label": label, "predicted": p}
                        for (q, label), p in zip(examples, predictions) if p != label]
    return report


def evaluate_retrieval(vector_store, data_dir: str) -> Dict[str, Dict[str, float]]:
    out = {}
    for split in ("retrieval_eval", "retrieval_test"):
        examples = _load(data_dir, split)
        if examples:
            out[split.replace("retrieval_", "")] = vector_store.evaluate(examples)
    return out


def answer_is_correct(answer: str, example: Dict) -> bool:
    text = answer.lower()
    return (all(m.lower() in text for m in example["must_include"])
            and not any(m.lower() in text for m in example.get("must_exclude", [])))


def evaluate_end_to_end(pipeline, data_dir: str) -> Dict:
    examples = _load(data_dir, "e2e_eval") or []
    rows, latencies = [], []
    for ex in examples:
        start = time.perf_counter()
        response = pipeline.answer(ex["query"])
        latencies.append((time.perf_counter() - start) * 1000)
        rows.append({
            "query": ex["query"], "expected_route": ex["route"], "route": response.route,
            "correct": answer_is_correct(response.answer, ex), "answer": response.answer,
        })
    by_route = {}
    for route in ("sql", "vector", "hybrid"):
        subset = [r for r in rows if r["expected_route"] == route]
        if subset:
            by_route[route] = sum(r["correct"] for r in subset) / len(subset)
    latencies.sort()
    correct = sum(r["correct"] for r in rows)
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows) if rows else 0.0,
        "accuracy_by_route": by_route,
        "routing_accuracy": sum(r["route"] == r["expected_route"] for r in rows) / len(rows) if rows else 0.0,
        "latency_ms_p50": latencies[len(latencies) // 2] if latencies else 0.0,
        "latency_ms_p95": latencies[int(len(latencies) * 0.95) - 1] if latencies else 0.0,
        "failures": [r for r in rows if not r["correct"]],
    }
