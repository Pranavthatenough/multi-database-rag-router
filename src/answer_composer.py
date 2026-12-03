"""
answer_composer.py
Writes the final answer offline, from the retrieved facts alone.

The original "extractive" mode pasted the retrieved context back to the
user. This composer instead writes a direct answer, sentence by sentence,
from what was actually retrieved, and cites where every fact came from:
[orders] for the database, [return_policy.txt] for a policy document. It
never adds a fact that isn't in the database rows, the policy verdict or
the retrieved passage, so it cannot hallucinate. When nothing relevant was
found, it says so and suggests what would help instead of guessing.
"""

import re
from datetime import date
from typing import List, Optional

from src.policy_engine import PolicyVerdict
from src.sql_store import SQLResult
from src.vector_store import RetrievedDoc, VectorResult, tokenize


def _money(x) -> str:
    return f"${float(x or 0):,.2f}"


def _date(iso: Optional[str]) -> str:
    if not iso:
        return ""
    d = date.fromisoformat(iso)
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'s' * (n != 1)}"


def _order_sentence(r: dict) -> str:
    qty = f"{r['quantity']} × " if r.get("quantity", 1) > 1 else ""
    parts = [f"Order {r['order_id']} ({qty}{r['product']}, {_money(r['total'])}) is {r['status']}"]
    if r["status"] == "Delivered" and r.get("delivered_date"):
        parts.append(f", delivered on {_date(r['delivered_date'])}")
    elif r.get("order_date"):
        parts.append(f", ordered on {_date(r['order_date'])}")
    if r.get("customer"):
        parts.append(f" for {r['customer']}")
    return "".join(parts) + "."


def _order_list(rows: List[dict], limit: int = 5) -> str:
    lines = [f"- Order {r['order_id']}: {r['product']}, {_money(r['total'])}, {r['status']} "
             f"({_date(r['order_date'])})" for r in rows[:limit]]
    if len(rows) > limit:
        lines.append(f"- and {len(rows) - limit} more")
    return "\n".join(lines)


class GroundedComposer:
    """Turns SQL rows, retrieved passages and policy verdicts into a cited answer."""

    SQL_CITE = "[orders database]"

    # ---- SQL ----

    def compose_sql(self, result: SQLResult) -> str:
        if result.error:
            return f"I couldn't run that database lookup safely ({result.error})."
        if result.intent is None:
            return ("I couldn't tell which order, customer or product you mean. Try including an order "
                    "number such as 1042, a customer number, or a product name.")
        rows, ent, cite = result.rows, result.entities, self.SQL_CITE
        if not rows:
            if "order_id" in ent:
                return f"I couldn't find order {ent['order_id']} in our records. {cite}"
            return f"No matching records were found. {cite}"
        r = rows[0]
        intent = result.intent
        who = r.get("customer") or (f"Customer {ent['customer_id']}" if "customer_id" in ent else "This customer")

        if intent in ("order_details", "customer_last_order", "customer_largest_order"):
            lead = {"customer_last_order": f"{who}'s most recent order: ",
                    "customer_largest_order": f"{who}'s largest order: "}.get(intent, "")
            return f"{lead}{_order_sentence(r)} {cite}"
        if intent == "customer_orders":
            return f"{who} has these orders, most recent first: {cite}\n{_order_list(rows)}"
        if intent == "customer_order_count":
            return f"{r['customer']} has placed {_plural(r['orders'], 'order')}. {cite}"
        if intent == "customer_total_spent":
            return (f"{r['customer']} has spent {_money(r['total_spent'])} across "
                    f"{_plural(r['orders'], 'order')}, not counting cancelled or refunded ones. {cite}")
        if intent == "customer_profile":
            return (f"Customer {r['customer_id']} is {r['customer']}, based in {r['city']}. Email: "
                    f"{r['email']}. Customer since {_date(r['joined_date'])}. {cite}")
        if intent == "product_price":
            extra = []
            if r.get("warranty_months"):
                extra.append(f"it has a {r['warranty_months']}-month warranty")
            if r.get("final_sale"):
                extra.append("it is a Final Sale item")
            tail = f" ({' and '.join(extra)})" if extra else ""
            return f"The {r['product']} costs {_money(r['price'])}{tail}. {cite}"
        if intent == "product_order_count":
            return (f"The {r['product']} has been ordered {_plural(r['orders'], 'time')} "
                    f"({_plural(r['units'], 'unit')}). {cite}")
        if intent == "category_products":
            items = ", ".join(f"{x['product']} ({_money(x['price'])})" for x in rows)
            return f"{result.query_description}: {items}. {cite}"
        if intent == "orders_by_status_count":
            return f"There are {_plural(r['orders'], 'order')} with status {r['status']}. {cite}"
        if intent in ("orders_by_status", "orders_in_month", "recent_orders"):
            return f"{result.query_description}: {cite}\n{_order_list(rows)}"
        if intent in ("orders_in_month_count", "order_count"):
            revenue = f", worth {_money(r['revenue'])}" if r.get("revenue") else ""
            return f"{result.query_description}: {_plural(r['orders'], 'order')}{revenue}. {cite}"
        if intent == "top_products":
            if len(rows) == 1:
                return (f"Our best-selling product is the {r['product']}, with {_plural(r['units'], 'unit')} "
                        f"sold across {_plural(r['orders'], 'order')}. {cite}")
            items = "\n".join(f"{i}. {x['product']}: {_plural(x['units'], 'unit')}" for i, x in enumerate(rows, 1))
            return f"Our best-selling products by units sold: {cite}\n{items}"
        if intent == "most_expensive_product":
            return f"Our most expensive product is the {r['product']} at {_money(r['price'])}. {cite}"
        if intent == "count_customers":
            return f"We have {_plural(r['customers'], 'customer')}. {cite}"
        if intent == "average_order_value":
            return (f"The average order value is {_money(r['average_order_value'])} across "
                    f"{_plural(r['orders'], 'order')}, excluding cancelled and refunded ones. {cite}")
        return f"{result.as_context_text()} {cite}"

    # ---- documents ----

    @staticmethod
    def best_sentences(passage: str, query: str, limit: int = 2) -> str:
        """The sentences of a passage that overlap the question most, in original order."""
        sentences = re.split(r"(?<=[.!?])\s+", passage.strip())
        if len(sentences) <= limit:
            return passage.strip()
        q = set(tokenize(query))
        scored = [(len(q & set(tokenize(s))), i) for i, s in enumerate(sentences)]
        keep = sorted(i for _, i in sorted(scored, key=lambda x: (-x[0], x[1]))[:limit])
        return " ".join(sentences[i] for i in keep)

    GENERIC = re.compile(r"\b(?:what(?:'s| is| are)|explain|tell me about|describe|summari[sz]e)\b"
                         r".*\b(?:polic(?:y|ies)|rules|terms)\b|^(?:what about|how does)\b.*\bwork", re.I)

    def is_generic(self, query: str) -> bool:
        """'What is your return policy?' wants an overview, not one detail."""
        return bool(self.GENERIC.search(query.strip()))

    def compose_overview(self, passages: List[RetrievedDoc]) -> str:
        doc = passages[0].doc_id
        return " ".join(p.text for p in passages) + f" [{doc}]"

    def compose_vector(self, result: VectorResult, query: str) -> str:
        if not result.docs:
            return ("I couldn't find anything about that in our policies. Could you rephrase the question, "
                    "or contact support for help?")
        top = result.docs[0]
        parts = [f"{self.best_sentences(top.text, query)} [{top.doc_id}]"]
        for other in result.docs[1:2]:
            if other.doc_id == top.doc_id and other.score >= 0.8 * top.score:
                parts.append(f"{self.best_sentences(other.text, query, 1)} [{other.doc_id}]")
        return " ".join(parts)

    # ---- hybrid ----

    def compose_hybrid(self, verdict: Optional[PolicyVerdict], order: Optional[dict],
                       sql_result: Optional[SQLResult], vector_result: Optional[VectorResult],
                       query: str, policy_passage: Optional[RetrievedDoc] = None) -> str:
        if verdict is not None and order is not None:
            lines = [f"{verdict.headline} [{verdict.citation}] {self.SQL_CITE}"]
            lines += [f"- {reason}" for reason in verdict.reasons]
            if policy_passage is not None:
                lines.append(f"\nPolicy: {self.best_sentences(policy_passage.text, query)} "
                             f"[{policy_passage.doc_id}]")
            return "\n".join(lines)
        # No specific order could be resolved: say so, then give the general policy
        pieces = []
        if sql_result is not None and sql_result.entities.get("order_id"):
            pieces.append(f"I couldn't find order {sql_result.entities['order_id']} in our records.")
        else:
            pieces.append("I couldn't tell which order you mean, so here is the general policy. "
                          "Include an order number to get an answer for your order.")
        if vector_result is not None and vector_result.docs:
            pieces.append(self.compose_vector(vector_result, query))
        return " ".join(pieces)
