"""Passage chunking, BM25, hybrid fusion, query expansion and retrieval metrics."""

import json
import os

import numpy as np
import pytest

from src.generate_sample_data import POLICY_DOCS
from src.query_expansion import expand, matched_terms
from src.vector_store import (BM25Retriever, VectorStore, reciprocal_rank_fusion,
                              split_passages, tokenize)


def _load(cfg, name):
    with open(os.path.join(cfg.paths.data_dir, f"{name}.json")) as f:
        return json.load(f)


def test_docs_load_and_split_into_passages(cfg):
    store = VectorStore(cfg)
    assert len(store.doc_ids) == len(POLICY_DOCS)
    assert len(store.passages) > len(POLICY_DOCS)
    assert all("#" in p.chunk_id for p in store.passages)


def test_split_passages_keeps_title():
    passages = split_passages("x.txt", "My Title\n\nFirst paragraph.\n\nSecond one.")
    assert [p.text for p in passages] == ["First paragraph.", "Second one."]
    assert passages[0].title == "My Title" and passages[1].chunk_id == "x.txt#1"


def test_tokenize_stems_and_drops_stop_words():
    assert tokenize("The returns were returned") == ["return", "return"]


def test_bm25_prefers_rarer_matching_term():
    bm25 = BM25Retriever(["refund refund policy", "shipping policy", "policy policy policy"])
    scores = bm25.scores("refund policy")
    assert scores.argmax() == 0 and scores[1] > 0


def test_rrf_rewards_agreement():
    a = np.array([3.0, 2.0, 1.0])
    b = np.array([1.0, 3.0, 2.0])
    fused = reciprocal_rank_fusion([a, b])
    assert fused.argmax() == 1  # ranked 2nd and 1st beats 1st and 3rd


def test_expansion_bridges_vocabulary():
    assert "international" in expand("Do you deliver abroad?")
    assert "warranty" in expand("Is my guarantee still valid?")
    assert "return" in expand("Can I send it back?")
    assert expand("What is your return policy?") == "What is your return policy?"
    assert matched_terms("my parcel came smashed")


@pytest.mark.parametrize("retriever", ["tfidf", "bm25", "hybrid"])
def test_search_finds_return_policy(cfg, retriever):
    result = VectorStore(cfg, retriever).search("What is your return policy?", top_k=1)
    assert result.docs[0].doc_id == "return_policy.txt"
    assert result.retriever == retriever


def test_expansion_finds_paraphrase(cfg):
    plain = VectorStore(cfg, "hybrid", expand_queries=False).search("Do you deliver abroad?", top_k=1)
    expanded = VectorStore(cfg, "hybrid", expand_queries=True).search("Do you deliver abroad?", top_k=1)
    assert expanded.docs and expanded.docs[0].doc_id == "international_shipping.txt"
    assert not plain.docs or plain.docs[0].doc_id != "international_shipping.txt"


def test_gibberish_returns_nothing(cfg):
    cfg.vector.min_similarity = 0.99
    for retriever in ("tfidf", "bm25", "hybrid"):
        result = VectorStore(cfg, retriever).search("zxqv blorf wug", top_k=3)
        assert result.docs == []
        assert "No relevant documents" in result.as_context_text()


def test_hybrid_beats_tfidf_on_heldout_questions(cfg):
    test_set = _load(cfg, "retrieval_test")
    baseline = VectorStore(cfg, "tfidf", expand_queries=False).evaluate(test_set)
    upgraded = VectorStore(cfg, "hybrid").evaluate(test_set)
    assert upgraded["mrr"] > baseline["mrr"]
    assert upgraded["passage_recall@3"] > baseline["passage_recall@3"]


def test_metrics_are_fractions(cfg):
    metrics = VectorStore(cfg).evaluate(_load(cfg, "retrieval_eval"))
    assert all(0.0 <= v <= 1.0 for v in metrics.values())
    assert metrics["passage_recall@1"] <= metrics["passage_recall@3"]


def test_original_precision_at_k(cfg):
    precision = VectorStore(cfg).precision_at_k(_load(cfg, "vector_eval"), k=1)
    assert 0.5 < precision <= 1.0


def test_unknown_retriever_raises(cfg):
    with pytest.raises(ValueError):
        VectorStore(cfg, "magic")
