"""Headless smoke tests for the dashboard using Streamlit's AppTest."""

import os

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")
pytest.importorskip("plotly")

APP = os.path.join(os.path.dirname(__file__), "..", "app", "dashboard.py")


@pytest.fixture
def app(data_dir, monkeypatch):
    monkeypatch.setenv("RAG_DATA_DIR", data_dir)
    def open_page(page=None):
        at = st_testing.AppTest.from_file(APP, default_timeout=120)
        at.run()
        if page:
            at.switch_page(page).run()
        assert not at.exception, at.exception
        return at
    return open_page


def test_ask_page_answers_default_question(app):
    at = app()
    assert any("1023" in m.value for m in at.markdown if "answer" in m.value)


def test_ask_page_handles_typed_question(app):
    at = app()
    at.text_input(key="query").set_value("How many orders has customer 5 placed?").run()
    assert not at.exception
    assert any(c.value.startswith("SELECT") for c in at.code)


def test_ask_page_with_original_settings(app):
    at = app()
    at.radio(key="classifier").set_value("tfidf_logreg").run()
    at.radio(key="answers").set_value("extractive").run()
    assert not at.exception


@pytest.mark.parametrize("study", ["Routing", "Retrieval", "End to end"])
def test_benchmarks_page(app, study):
    at = app("views/benchmarks.py")
    control = next(s for s in at.get("button_group") if "Study" in str(s.proto.label))
    control.set_value(study).run()
    assert not at.exception


def test_sandbox_blocks_delete(app):
    at = app("views/sandbox.py")
    at.button[0].click().run()
    assert not at.exception
    assert any("Only SELECT" in e.value for e in at.error)
