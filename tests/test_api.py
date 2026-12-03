"""REST API tests using FastAPI's test client."""

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from src import api  # noqa: E402


@pytest.fixture(scope="module")
def client(data_dir):
    api.STATE["pipeline"] = api.build_pipeline(data_dir)
    with TestClient(api.app) as c:
        yield c
    api.STATE.clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["documents"] == 12 and body["router"] == "entity_aware"


def test_route(client):
    body = client.post("/route", json={"query": "How many orders has customer 5 placed?"}).json()
    assert body["route"] == "sql"
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6


def test_ask_without_trace(client):
    body = client.post("/ask", json={"query": "Can I still return order 1023?"}).json()
    assert body["route"] == "hybrid" and "1023" in body["answer"]
    assert body["citations"] and body["trace"] is None


def test_ask_with_trace(client):
    body = client.post("/ask", json={"query": "What is the status of order 1023?", "trace": True}).json()
    assert body["trace"]["sql_result"]["sql_used"].startswith("SELECT")
    assert body["trace"]["sql_result"]["params"] == [1023]


def test_validation(client):
    assert client.post("/ask", json={"query": ""}).status_code == 422
    assert client.post("/ask", json={}).status_code == 422
