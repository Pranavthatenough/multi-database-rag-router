"""Intent recognition, entity extraction and the read-only SQL sandbox."""

import sqlite3

import pytest

from src.sql_safety import SafeSQLExecutor, UnsafeQueryError
from src.sql_store import SQLStore


@pytest.fixture
def store(cfg):
    return SQLStore(cfg)


# ---- entity extraction ----

def test_extract_order_id():
    assert SQLStore.extract_order_id("What is the status of order 1023?") == 1023
    assert SQLStore.extract_order_id("order number 1050 please") == 1050
    assert SQLStore.extract_order_id("Has #1042 shipped?") == 1042
    assert SQLStore.extract_order_id("no id here") is None


def test_extract_customer_id():
    assert SQLStore.extract_customer_id("Show me orders for customer 5") == 5
    assert SQLStore.extract_customer_id("customer id 12") == 12
    assert SQLStore.extract_customer_id("no customer mentioned") is None


def test_year_is_not_an_order_id(store):
    ent = store.extract_entities("How many orders were placed in 2026?")
    assert ent.order_id is None and ent.year == 2026 and ent.status is None


def test_customer_number_is_not_an_order_id(store):
    ent = store.extract_entities("Show orders for customer 12")
    assert ent.customer_id == 12 and ent.order_id is None


def test_known_customer_name_and_partial_product(store):
    ent = store.extract_entities("What has Rahul Patel bought, and how much is the keyboard?")
    assert ent.customer_name == "rahul patel"
    assert ent.product == "Mechanical Keyboard"


def test_unknown_name_is_ignored(store):
    assert store.extract_entities("What has Zed Nobody ordered?").customer_name is None


# ---- intents ----

@pytest.mark.parametrize("query, intent", [
    ("What is the status of order 1023?", "order_details"),
    ("Is 1203 delivered?", "order_details"),
    ("How many orders has customer 5 placed?", "customer_order_count"),
    ("Total revenue from customer 8?", "customer_total_spent"),
    ("Contact email of customer 44", "customer_profile"),
    ("When did customer 25 last order?", "customer_last_order"),
    ("Price check on the Standing Desk", "product_price"),
    ("How many Smart Watch orders have we had?", "product_order_count"),
    ("Which items are in Furniture?", "category_products"),
    ("Count the orders that got cancelled", "orders_by_status_count"),
    ("Orders placed during March?", "orders_in_month"),
    ("What are our top 5 best-selling products?", "top_products"),
    ("What's the most expensive product?", "most_expensive_product"),
    ("Number of customers on file?", "count_customers"),
    ("What is the average order value?", "average_order_value"),
    ("How many orders were placed in 2026?", "order_count"),
])
def test_intents(store, query, intent):
    result = store.resolve_and_query(query)
    assert result.intent == intent
    assert result.error is None and result.rows


def test_count_matches_database(store, cfg):
    conn = sqlite3.connect(cfg.paths.sqlite_path)
    expected = conn.execute("SELECT COUNT(*) FROM orders WHERE customer_id = 5").fetchone()[0]
    conn.close()
    assert store.resolve_and_query("How many orders has customer 5 placed?").rows[0]["orders"] == expected


def test_top_n_respected(store):
    assert len(store.resolve_and_query("What are our top 3 products?").rows) == 3


def test_policy_question_has_no_sql_intent(store):
    result = store.resolve_and_query("What is your return policy?")
    assert result.intent is None and not result.rows


def test_target_order_from_customer(store):
    order = store.resolve_target_order("Can customer 5 return their last order?")
    assert order is not None and order["customer_id"] == 5


def test_backwards_compatible_lookups(store):
    assert store.lookup_order(1023).rows[0]["order_id"] == 1023
    assert store.lookup_order(99999).rows == []
    assert store.lookup_customer_orders(customer_id=5).rows


# ---- sandbox ----

@pytest.fixture
def executor(cfg):
    return SafeSQLExecutor(cfg.paths.sqlite_path, timeout_ms=300, max_rows=20)


@pytest.mark.parametrize("sql", [
    "DROP TABLE orders",
    "DELETE FROM orders",
    "UPDATE orders SET total = 0",
    "INSERT INTO customers VALUES (999, 'x', 'y', 'z', 'c', '2020-01-01')",
    "SELECT 1; DROP TABLE orders",
    "PRAGMA table_info(orders)",
    "ATTACH DATABASE 'other.db' AS other",
    "SELECT load_extension('evil')",
    "SELECT * FROM pragma_table_info('orders')",
    "",
])
def test_sandbox_blocks_dangerous_sql(executor, sql):
    with pytest.raises(UnsafeQueryError):
        executor.run(sql)


def test_sandbox_times_out_runaway_query(executor):
    with pytest.raises(UnsafeQueryError, match="time limit"):
        executor.run("WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) "
                     "SELECT MAX(n) FROM r")


def test_sandbox_caps_rows(executor):
    outcome = executor.run("SELECT * FROM orders")
    assert len(outcome.rows) == 20 and outcome.truncated


def test_database_unchanged_after_attacks(executor, cfg):
    for sql in ("DELETE FROM orders", "SELECT 1; DELETE FROM orders"):
        with pytest.raises(UnsafeQueryError):
            executor.run(sql)
    assert executor.run("SELECT COUNT(*) AS n FROM orders").rows[0]["n"] == 300


class _FakeLLM:
    def __init__(self, sql):
        self.sql = sql

    def generate(self, prompt):
        assert "CREATE TABLE orders" in prompt  # the schema is in the prompt
        return self.sql


def test_llm_sql_runs_in_sandbox(store):
    store.cfg.sql.allow_llm_sql = True
    good = store.resolve_and_query("Which city has the most customers?",
                                   llm=_FakeLLM("SELECT city, COUNT(*) AS n FROM customers "
                                                "GROUP BY city ORDER BY n DESC LIMIT 1"))
    assert good.intent == "llm_sql" and good.rows
    bad = store.resolve_and_query("Which city has the most customers?",
                                  llm=_FakeLLM("DROP TABLE customers"))
    assert bad.error and not bad.rows
