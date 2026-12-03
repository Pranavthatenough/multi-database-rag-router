"""
test_query_router.py
Tests for the routing classifier -- both rule-based and TF-IDF+LogReg
backends -- to make sure sql/vector/hybrid decisions are sane.
Run with:
    pytest tests/test_query_router.py -v
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import get_config
from src.query_router import QueryRouter


def _cfg_for(tmp_path, classifier="tfidf_logreg"):
    cfg = get_config()
    cfg.paths.data_dir = str(tmp_path)
    cfg.router.classifier = classifier
    return cfg


def _write_labeled_queries(tmp_path):
    import json
    examples = [
        {"query": "What is the status of order 1023?", "label": "sql"},
        {"query": "Show me all orders for customer 5", "label": "sql"},
        {"query": "What is your return policy?", "label": "vector"},
        {"query": "How do I reset my password?", "label": "vector"},
        {"query": "Can I return order 1023 given your return policy?", "label": "hybrid"},
        {"query": "Is customer 5's last order eligible for warranty?", "label": "hybrid"},
        {"query": "What is the price of a keyboard?", "label": "sql"},
        {"query": "Do you ship internationally?", "label": "vector"},
    ]
    with open(os.path.join(tmp_path, "labeled_queries.json"), "w") as f:
        json.dump(examples, f)
    return examples


def test_rule_based_sql_route(tmp_path):
    cfg = _cfg_for(tmp_path, classifier="rule_based")
    router = QueryRouter(cfg)
    decision = router.classify("What is the status of order 1023?")
    assert decision.route == "sql"


def test_rule_based_vector_route(tmp_path):
    cfg = _cfg_for(tmp_path, classifier="rule_based")
    router = QueryRouter(cfg)
    decision = router.classify("What is your return policy?")
    assert decision.route == "vector"


def test_rule_based_hybrid_route(tmp_path):
    cfg = _cfg_for(tmp_path, classifier="rule_based")
    router = QueryRouter(cfg)
    decision = router.classify("Can I return order 1023 given your return policy?")
    assert decision.route == "hybrid"


def test_tfidf_router_trains_and_predicts(tmp_path):
    examples_json = _write_labeled_queries(tmp_path)
    cfg = _cfg_for(tmp_path, classifier="tfidf_logreg")
    router = QueryRouter(cfg)

    examples = [(e["query"], e["label"]) for e in examples_json]
    accuracy = router.train(examples)
    assert 0.0 <= accuracy <= 1.0

    decision = router.classify("What is the status of order 1023?")
    assert decision.route in ("sql", "vector", "hybrid")
    assert decision.method == "tfidf_logreg"


def test_low_confidence_falls_back_to_hybrid(tmp_path):
    examples_json = _write_labeled_queries(tmp_path)
    cfg = _cfg_for(tmp_path, classifier="tfidf_logreg")
    cfg.router.confidence_threshold = 0.99  # force everything below threshold
    router = QueryRouter(cfg)
    examples = [(e["query"], e["label"]) for e in examples_json]
    router.train(examples)

    decision = router.classify("Some ambiguous query about stuff")
    assert decision.route == "hybrid"


def test_evaluate_returns_fraction(tmp_path):
    examples_json = _write_labeled_queries(tmp_path)
    cfg = _cfg_for(tmp_path, classifier="tfidf_logreg")
    router = QueryRouter(cfg)
    examples = [(e["query"], e["label"]) for e in examples_json]
    router.train(examples)

    accuracy = router.evaluate(examples)
    assert 0.0 <= accuracy <= 1.0


# ---- entity-aware router (uses the full generated dataset) ----

import pytest  # noqa: E402

from src.query_router import EntityFeaturizer  # noqa: E402
from src.sql_store import SQLStore  # noqa: E402


@pytest.fixture
def trained(cfg):
    def make(classifier):
        cfg.router.classifier = classifier
        router = QueryRouter(cfg, SQLStore(cfg) if classifier == "entity_aware" else None)
        accuracy = router.train()
        return router, accuracy
    return make


def test_delexicalise_replaces_specific_values(cfg):
    featurizer = EntityFeaturizer(SQLStore(cfg))
    text = featurizer.delexicalise("Can Rahul Patel return order 1042 or the Standing Desk?")
    assert "1042" not in text and "Rahul" not in text and "Standing Desk" not in text
    assert "ORDER_ID" in text and "PERSON" in text and "PRODUCT" in text


def test_train_reports_accuracy_on_unseen_queries(trained, cfg):
    router, accuracy = trained("entity_aware")
    assert accuracy == router.evaluate(router.load_test_queries())


def test_entity_aware_beats_original_on_unseen_queries(trained):
    _, original = trained("tfidf_logreg")
    _, upgraded = trained("entity_aware")
    assert upgraded > 0.85
    assert upgraded > original + 0.15


@pytest.mark.parametrize("query, route", [
    ("What is your return policy?", "vector"),
    ("Do you deliver abroad?", "vector"),
    ("How many orders has customer 5 placed?", "sql"),
    ("Is 1203 delivered?", "sql"),
    ("Can I still return order 1023?", "hybrid"),
    ("Can Rahul Patel cancel his last order?", "hybrid"),
])
def test_entity_aware_routes(trained, query, route):
    router, _ = trained("entity_aware")
    assert router.classify(query).route == route


def test_decision_carries_probabilities(trained):
    router, _ = trained("entity_aware")
    decision = router.classify("Where is order 1042?")
    assert set(decision.probabilities) == {"hybrid", "sql", "vector"}
    assert abs(sum(decision.probabilities.values()) - 1) < 1e-6


def test_low_confidence_is_flagged(trained):
    router, _ = trained("entity_aware")
    router.cfg.router.confidence_threshold = 0.999
    decision = router.classify("Where is order 1042?")
    assert decision.route == "hybrid" and decision.fell_back


def test_changing_classifier_without_retraining_raises(trained):
    router, _ = trained("entity_aware")
    router.cfg.router.classifier = "tfidf_logreg"
    with pytest.raises(RuntimeError):
        router.classify("Where is order 1042?")
