"""End-to-end pipeline: routing, grounded answers, citations, abstention and the trace."""

import json
import os

import pytest

from src.prompt_builder import build_prompt
from src.rag_pipeline import RAGPipeline


@pytest.fixture(scope="module")
def pipeline(data_dir, tmp_path_factory):
    from src.config import get_config
    return RAGPipeline.build(get_config(data_dir=data_dir, output_dir=str(tmp_path_factory.mktemp("out"))))


def test_sql_answer_is_a_sentence_with_a_citation(pipeline):
    response = pipeline.answer("What is the status of order 1023?")
    assert response.route == "sql"
    assert response.answer.startswith("Order 1023")
    assert "orders database" in response.citations


def test_policy_overview_starts_with_the_return_window(pipeline):
    response = pipeline.answer("What is your return policy?")
    assert response.route == "vector"
    assert "30 days" in response.answer and "return_policy.txt" in response.citations


def test_hybrid_answer_gives_a_verdict(pipeline):
    response = pipeline.answer("Can I still return order 1023?")
    assert response.route == "hybrid"
    assert response.policy_verdict is not None and response.target_order["order_id"] == 1023
    assert "1023" in response.answer and len(response.citations) >= 2


def test_customer_by_name(pipeline):
    response = pipeline.answer("Can Rahul Patel cancel his last order?")
    assert response.route == "hybrid" and "cancel" in response.answer


def test_off_topic_question_abstains(pipeline):
    response = pipeline.answer("What is the meaning of life?")
    assert response.abstained and not response.citations


def test_unknown_order_is_flagged(pipeline):
    response = pipeline.answer("Is order 9999 still under warranty?")
    assert "couldn't find order 9999" in response.answer


def test_trace_is_json_serialisable(pipeline):
    trace = pipeline.answer("Can I still return order 1023?").to_dict()
    json.dumps(trace)
    assert {"route", "total"} <= set(trace) | set(trace["timings_ms"])
    assert trace["sql_result"]["sql_used"].startswith("SELECT")


def test_end_to_end_accuracy(pipeline, data_dir):
    with open(os.path.join(data_dir, "e2e_eval.json")) as f:
        examples = json.load(f)
    correct = 0
    for ex in examples:
        answer = pipeline.answer(ex["query"]).answer.lower()
        correct += all(m.lower() in answer for m in ex["must_include"])
    assert correct / len(examples) >= 0.85


def test_hybrid_prompt_includes_policy_check_and_citation_rule():
    prompt = build_prompt("hybrid", "Can I return order 1?", "Order 1: Delivered", "Return policy text",
                          policy_context="Yes, order 1 can still be returned.", cite=True).prompt_text
    assert "Policy check" in prompt and "can still be returned" in prompt
    assert "Cite every fact" in prompt


class _EchoLLM:
    def generate(self, prompt):
        return "LLM ANSWER"


def test_llm_provider_receives_the_prompt(pipeline):
    pipeline.cfg.llm.provider = "openai"
    original = pipeline.llm
    pipeline.llm = _EchoLLM()
    try:
        response = pipeline.answer("What is your return policy?")
        assert response.answer == "LLM ANSWER" and "Cite every fact" in response.prompt_text
    finally:
        pipeline.llm = original
        pipeline.cfg.llm.provider = "grounded"
