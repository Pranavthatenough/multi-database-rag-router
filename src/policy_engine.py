"""
policy_engine.py
Applies store policy to a specific order, so hybrid questions ("Can I still
return order 1023?") get a real verdict instead of an order record and a
policy paragraph side by side.

Each check returns a PolicyVerdict: a yes / no / not-applicable decision, a
one-sentence headline, the reasons behind it, and the policy document it
relies on (cited in the answer). The rules mirror the policy documents in
data/docs/ and are written as plain, testable functions.
"""

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import List, Optional

RETURN_WINDOW_DAYS = 30
DAMAGE_REPORT_HOURS = 48
LATE_AFTER_BUSINESS_DAYS = 10

TOPICS = {
    "cancellation": r"\bcancel\w*|\bcall(?:ing)? off\b|\bback out\b|\bstop (?:the|my) order\b",
    "damaged": r"\bbroken\b|\bbroke\b|\bdamaged?\b|\bsmashed\b|\bcracked\b|\barrived (?:broken|damaged)\b"
               r"|\bmissing\b|\bfaulty\b",
    "warranty": r"\bwarrant\w*|\bguarantee\w*|\bcovered\b|\bcoverage\b|\bdefect\w*|\brepair\w*",
    "delivery": r"\blate\b|\bdelayed\b|\boverdue\b|\bhasn'?t (?:arrived|come)\b|\bnot arrived\b|\bwhere is\b",
    "return": r"\breturn\w*|\bsend\w*(?:\s+\w+){0,2}\s+back\b|\brefund\w*|\bmoney back\b|\bexchange\b",
}


@dataclass
class PolicyVerdict:
    topic: str
    allowed: Optional[bool]          # None when the question doesn't apply to this order
    headline: str
    reasons: List[str] = field(default_factory=list)
    citation: str = ""               # policy document, e.g. "return_policy.txt"
    order_id: Optional[int] = None


def detect_topic(query: str) -> Optional[str]:
    """Which policy a question is about. Order matters: "faulty, is it under warranty?"
    is a warranty question, "can I cancel" beats "refund"."""
    q = query.lower()
    if re.search(TOPICS["warranty"], q):
        return "warranty"
    for topic in ("cancellation", "damaged", "delivery", "return"):
        if re.search(TOPICS[topic], q):
            return topic
    return None


def _days(a: date, b: date) -> int:
    return (b - a).days


def _fmt(d: date) -> str:
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def _add_months(d: date, months: int) -> date:
    month = d.month - 1 + months
    year = d.year + month // 12
    month = month % 12 + 1
    day = min(d.day, [31, 29 if year % 4 == 0 and (year % 100 or year % 400 == 0) else 28,
                      31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1])
    return date(year, month, day)


def _business_days(start: date, end: date) -> int:
    days, current = 0, start
    while current < end:
        current += timedelta(days=1)
        days += current.weekday() < 5
    return days


class PolicyEngine:
    def __init__(self, today: date):
        self.today = today

    def check(self, order: dict, query: str, topic: Optional[str] = None) -> PolicyVerdict:
        topic = topic or detect_topic(query) or "return"
        check = {
            "return": self.check_return,
            "warranty": self.check_warranty,
            "cancellation": self.check_cancellation,
            "damaged": self.check_damaged,
            "delivery": self.check_delivery,
        }[topic]
        verdict = check(order)
        verdict.order_id = order["order_id"]
        return verdict

    # ---- individual policies ----

    def check_return(self, o: dict) -> PolicyVerdict:
        oid, status, product = o["order_id"], o["status"], o["product"]
        cite = "return_policy.txt"
        if status == "Cancelled":
            return PolicyVerdict("return", None, f"Order {oid} was cancelled, so there is nothing to return.",
                                 ["Cancelled orders are refunded in full automatically."], "cancellation_policy.txt")
        if status == "Refunded":
            return PolicyVerdict("return", None, f"Order {oid} has already been returned and refunded.",
                                 [], "refund_policy.txt")
        if status in ("Placed", "Shipped"):
            extra = (["It hasn't shipped yet, so you can cancel it instead for a full refund."]
                     if status == "Placed" else
                     [f"Once it arrives you will have {RETURN_WINDOW_DAYS} days to return it."])
            return PolicyVerdict("return", None, f"Order {oid} hasn't been delivered yet, so it can't be "
                                 "returned yet.", extra, cite)
        if o.get("final_sale"):
            return PolicyVerdict("return", False, f"Order {oid} can no longer be returned: the {product} "
                                 "is a Final Sale item, and Final Sale items cannot be returned.", [], cite)
        delivered = date.fromisoformat(o["delivered_date"])
        age = _days(delivered, self.today)
        if age <= RETURN_WINDOW_DAYS:
            left = RETURN_WINDOW_DAYS - age
            return PolicyVerdict(
                "return", True,
                f"Yes, order {oid} can still be returned. It was delivered on {_fmt(delivered)}, {age} days ago, "
                f"which is inside the {RETURN_WINDOW_DAYS}-day return window ({left} day{'s' * (left != 1)} left).",
                ["The item must be unused and in its original packaging.",
                 "A $5.99 return shipping fee is deducted unless the item arrived damaged or defective."], cite)
        return PolicyVerdict(
            "return", False,
            f"No, order {oid} can no longer be returned. It was delivered on {_fmt(delivered)}, {age} days ago, "
            f"and the return window closes {RETURN_WINDOW_DAYS} days after delivery.",
            self._warranty_hint(o, delivered), cite)

    def _warranty_hint(self, o: dict, delivered: date) -> List[str]:
        months = o.get("warranty_months") or 0
        if months and self.today <= _add_months(delivered, months):
            return [f"It is still covered by the {months}-month warranty if it has a defect."]
        return []

    def check_warranty(self, o: dict) -> PolicyVerdict:
        oid, product, months = o["order_id"], o["product"], o.get("warranty_months") or 0
        cite = "warranty_policy.txt"
        if months == 0:
            return PolicyVerdict(
                "warranty", False,
                f"Order {oid} has no extended warranty: {o['category']} products such as the {product} "
                f"are only covered by the {RETURN_WINDOW_DAYS}-day return window.", [], cite)
        if o["status"] in ("Cancelled", "Refunded"):
            return PolicyVerdict("warranty", None, f"Order {oid} was {o['status'].lower()}, so no warranty "
                                 "applies.", [], cite)
        if not o.get("delivered_date"):
            return PolicyVerdict("warranty", None, f"Order {oid} hasn't been delivered yet. Its {months}-month "
                                 "warranty starts on the delivery date.", [], cite)
        delivered = date.fromisoformat(o["delivered_date"])
        ends = _add_months(delivered, months)
        if self.today <= ends:
            return PolicyVerdict(
                "warranty", True,
                f"Yes, order {oid} is still under warranty. The {product} has a {months}-month warranty from "
                f"delivery on {_fmt(delivered)}, so it runs until {_fmt(ends)}.",
                ["It covers defects in materials and workmanship, not accidental or water damage.",
                 "To claim, contact support with the order number, a description and a photo."], cite)
        return PolicyVerdict(
            "warranty", False,
            f"No, order {oid} is no longer under warranty. The {months}-month warranty on the {product} "
            f"ended on {_fmt(ends)}.", [], cite)

    def check_cancellation(self, o: dict) -> PolicyVerdict:
        oid, status = o["order_id"], o["status"]
        cite = "cancellation_policy.txt"
        if status == "Placed":
            return PolicyVerdict(
                "cancellation", True,
                f"Yes, order {oid} can still be cancelled free of charge because it hasn't shipped yet.",
                ["Cancel it from your order history or contact support. The refund usually arrives within "
                 "3 business days."], cite)
        if status in ("Cancelled", "Refunded"):
            return PolicyVerdict("cancellation", None, f"Order {oid} has already been {status.lower()}.", [], cite)
        follow_up = (f"Once it arrives you can return it within {RETURN_WINDOW_DAYS} days."
                     if status == "Shipped" else
                     "You can still check whether it qualifies for a return instead.")
        return PolicyVerdict(
            "cancellation", False,
            f"No, order {oid} can no longer be cancelled because it has already "
            f"{'shipped' if status == 'Shipped' else 'been delivered'}.", [follow_up], cite)

    def check_damaged(self, o: dict) -> PolicyVerdict:
        oid = o["order_id"]
        cite = "damaged_items.txt"
        if not o.get("delivered_date"):
            return PolicyVerdict("damaged", None, f"Order {oid} hasn't been delivered yet.", [], cite)
        delivered = date.fromisoformat(o["delivered_date"])
        hours = _days(delivered, self.today) * 24
        if hours <= DAMAGE_REPORT_HOURS:
            return PolicyVerdict(
                "damaged", True,
                f"Order {oid} was delivered within the last {DAMAGE_REPORT_HOURS} hours, so you can report the "
                "damage now for a free replacement or a full refund.",
                ["Include photos of the item and the packaging."], cite)
        reasons = []
        warranty = self.check_warranty(o)
        if warranty.allowed:
            reasons.append(warranty.headline)
        return PolicyVerdict(
            "damaged", False,
            f"Damage to order {oid} needed reporting within {DAMAGE_REPORT_HOURS} hours of delivery "
            f"on {_fmt(delivered)}, so the damaged-item replacement no longer applies.", reasons, cite)

    def check_delivery(self, o: dict) -> PolicyVerdict:
        oid, status = o["order_id"], o["status"]
        cite = "shipping_policy.txt"
        if status == "Delivered":
            return PolicyVerdict("delivery", None,
                                 f"Order {oid} was delivered on {_fmt(date.fromisoformat(o['delivered_date']))}.",
                                 ["If you can't find it, contact support so we can check with the carrier."], cite)
        if status == "Placed":
            return PolicyVerdict("delivery", None, f"Order {oid} hasn't shipped yet. Standard shipping takes 5 "
                                 "to 7 business days once it leaves the warehouse.", [], cite)
        if status == "Shipped":
            ordered = date.fromisoformat(o["order_date"])
            waited = _business_days(ordered, self.today)
            if waited >= LATE_AFTER_BUSINESS_DAYS:
                return PolicyVerdict("delivery", True, f"Order {oid} is late: it has been {waited} business days, "
                                     "so contact support and we will investigate with the carrier.", [], cite)
            return PolicyVerdict("delivery", False, f"Order {oid} is on its way ({waited} business days so far). "
                                 f"Contact support if it hasn't arrived after {LATE_AFTER_BUSINESS_DAYS} "
                                 "business days.", [], cite)
        return PolicyVerdict("delivery", None, f"Order {oid} was {status.lower()}.", [], cite)
