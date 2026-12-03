"""Policy rules applied to specific orders."""

from datetime import date, timedelta

import pytest

from src.policy_engine import PolicyEngine, detect_topic

TODAY = date(2026, 11, 30)


def order(**overrides):
    base = dict(order_id=1500, status="Delivered", product="Mechanical Keyboard", category="Electronics",
                warranty_months=12, final_sale=0, order_date="2026-11-01", delivered_date="2026-11-05",
                total=79.99, quantity=1)
    base.update(overrides)
    return base


def delivered(days_ago):
    return (TODAY - timedelta(days=days_ago)).isoformat()


@pytest.fixture
def engine():
    return PolicyEngine(TODAY)


@pytest.mark.parametrize("query, topic", [
    ("Can I return order 1023?", "return"),
    ("Can I send it back?", "return"),
    ("Is order 1023 still under warranty?", "warranty"),
    ("Order 1222 is faulty, is it within warranty?", "warranty"),
    ("Can I cancel order 1299?", "cancellation"),
    ("Order 1150 arrived broken", "damaged"),
    ("Order 1077 is late", "delivery"),
    ("Tell me about order 1077", None),
])
def test_detect_topic(query, topic):
    assert detect_topic(query) == topic


def test_return_inside_and_on_the_edge_of_the_window(engine):
    assert engine.check_return(order(delivered_date=delivered(10))).allowed is True
    assert engine.check_return(order(delivered_date=delivered(30))).allowed is True
    late = engine.check_return(order(delivered_date=delivered(31)))
    assert late.allowed is False and "can no longer be returned" in late.headline


def test_final_sale_cannot_be_returned(engine):
    verdict = engine.check_return(order(final_sale=1, delivered_date=delivered(3)))
    assert verdict.allowed is False and "Final Sale" in verdict.headline


def test_late_return_points_to_warranty(engine):
    verdict = engine.check_return(order(delivered_date=delivered(60)))
    assert any("warranty" in r for r in verdict.reasons)


def test_return_not_applicable_before_delivery(engine):
    verdict = engine.check_return(order(status="Placed", delivered_date=None))
    assert verdict.allowed is None and any("cancel" in r for r in verdict.reasons)


def test_warranty_by_category(engine):
    assert engine.check_warranty(order(delivered_date=delivered(200))).allowed is True
    assert engine.check_warranty(order(delivered_date=delivered(400))).allowed is False
    chair = order(product="Office Chair", category="Furniture", warranty_months=24, delivered_date=delivered(400))
    assert engine.check_warranty(chair).allowed is True
    shoes = engine.check_warranty(order(product="Running Shoes", category="Footwear", warranty_months=0))
    assert shoes.allowed is False and "no extended warranty" in shoes.headline


def test_cancellation_only_before_shipping(engine):
    assert engine.check_cancellation(order(status="Placed", delivered_date=None)).allowed is True
    assert engine.check_cancellation(order(status="Shipped", delivered_date=None)).allowed is False
    assert engine.check_cancellation(order(status="Delivered")).allowed is False
    assert engine.check_cancellation(order(status="Cancelled")).allowed is None


def test_damage_must_be_reported_within_48_hours(engine):
    assert engine.check_damaged(order(delivered_date=delivered(1))).allowed is True
    assert engine.check_damaged(order(delivered_date=delivered(5))).allowed is False


def test_verdict_cites_policy_and_order(engine):
    verdict = engine.check(order(delivered_date=delivered(5)), "Can I return this?")
    assert verdict.citation == "return_policy.txt" and verdict.order_id == 1500
