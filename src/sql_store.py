"""
sql_store.py
Turns a natural-language question into a safe, parameterised SQL query.

Instead of letting a model write free-form SQL, the store recognises an
*intent* (order details, order count, total spent, best sellers, orders in a
month...) and the entities in the question (order IDs, customers, products,
categories, statuses, months), then fills a fixed SQL template. Entities are
checked against the database, so "2026" is not mistaken for an order ID and
"Grace Chen" only matches a customer who exists.

Every query, including the optional LLM-written fallback, runs through
`SafeSQLExecutor` (see sql_safety.py): read-only, single SELECT, allow-listed
functions, a time limit and a row cap.
"""

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple

from src.config import Config
from src.sql_safety import SafeSQLExecutor, UnsafeQueryError

STATUS_WORDS = {
    "placed": "Placed", "shipped": "Shipped", "delivered": "Delivered",
    "cancelled": "Cancelled", "canceled": "Cancelled", "refunded": "Refunded",
}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]

ORDER_COLUMNS = """
    o.order_id, o.status, o.order_date, o.delivered_date, o.quantity, o.total,
    p.name AS product, p.category, p.price, p.warranty_months, p.final_sale,
    c.customer_id, c.first_name || ' ' || c.last_name AS customer
"""
ORDER_JOINS = """
    FROM orders o
    JOIN products p ON o.product_id = p.product_id
    JOIN customers c ON o.customer_id = c.customer_id
"""


@dataclass
class SQLResult:
    rows: List[dict] = field(default_factory=list)
    query_description: str = ""
    sql_used: str = ""
    params: Tuple = ()
    intent: Optional[str] = None
    entities: Dict = field(default_factory=dict)
    error: Optional[str] = None
    truncated: bool = False

    def as_context_text(self) -> str:
        if self.error:
            return f"The database query was rejected: {self.error}"
        if not self.rows:
            return "No matching records were found in the database."
        lines = [self.query_description + ":"]
        for row in self.rows:
            lines.append(" - " + ", ".join(f"{k}: {v}" for k, v in row.items()))
        if self.truncated:
            lines.append(" - (more rows not shown)")
        return "\n".join(lines)


@dataclass
class Entities:
    order_id: Optional[int] = None
    customer_id: Optional[int] = None
    customer_name: Optional[str] = None
    product: Optional[str] = None
    category: Optional[str] = None
    status: Optional[str] = None
    month: Optional[int] = None
    year: Optional[int] = None

    def as_dict(self) -> Dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class SQLStore:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.db_path = cfg.paths.sqlite_path
        self.executor = SafeSQLExecutor(self.db_path, timeout_ms=cfg.sql.timeout_ms,
                                        max_rows=max(cfg.sql.max_rows_returned, 50))
        self._known = None

    # ------------------------------------------------------------------
    # Known entities (loaded once, so extraction is grounded in the data)
    # ------------------------------------------------------------------

    @property
    def known(self) -> Dict:
        if self._known is None:
            # Internal lookups are not capped like user-facing queries
            loader = SafeSQLExecutor(self.db_path, timeout_ms=self.cfg.sql.timeout_ms * 4, max_rows=100_000)
            run = lambda sql: loader.run(sql).rows  # noqa: E731
            bounds = run("SELECT MIN(order_id) AS lo, MAX(order_id) AS hi FROM orders")[0]
            customers = run("SELECT customer_id, first_name, last_name FROM customers")
            first_counts: Dict[str, int] = {}
            for c in customers:
                first_counts[c["first_name"].lower()] = first_counts.get(c["first_name"].lower(), 0) + 1
            today = run("SELECT value FROM meta WHERE key = 'today'") if self._has_meta() else []
            self._known = {
                "order_range": (bounds["lo"] or 0, bounds["hi"] or 0),
                "max_customer": max((c["customer_id"] for c in customers), default=0),
                "full_names": {f"{c['first_name']} {c['last_name']}".lower(): c["customer_id"]
                               for c in customers},
                "unique_first": {c["first_name"].lower(): c["customer_id"] for c in customers
                                 if first_counts[c["first_name"].lower()] == 1},
                "products": [r["name"] for r in run("SELECT name FROM products")],
                "categories": [r["category"] for r in run("SELECT DISTINCT category FROM products")],
                "today": date.fromisoformat(today[0]["value"]) if today else date.today(),
            }
        return self._known

    def _has_meta(self) -> bool:
        rows = self.executor.run("SELECT name FROM sqlite_master WHERE type='table' AND name='meta'").rows
        return bool(rows)

    @property
    def today(self) -> date:
        return self.known["today"]

    # ------------------------------------------------------------------
    # Entity extraction
    # ------------------------------------------------------------------

    @staticmethod
    def extract_order_id(query: str) -> Optional[int]:
        """Order ID mentioned with an explicit marker, or a bare 4-6 digit number."""
        match = re.search(r"\b(?:order|purchase)\s*(?:#|number|no\.?|id)?\s*(\d{3,6})\b|#\s*(\d{3,6})\b",
                          query, re.IGNORECASE)
        if match:
            return int(match.group(1) or match.group(2))
        match = re.search(r"(?<![\$.\d])\b(\d{4,6})\b(?!\s*%)", query)
        return int(match.group(1)) if match else None

    @staticmethod
    def extract_customer_id(query: str) -> Optional[int]:
        match = re.search(r"\bcustomer\s*(?:#|id|number|no\.?)?\s*(\d{1,4})\b", query, re.IGNORECASE)
        return int(match.group(1)) if match else None

    def extract_customer_name(self, query: str) -> Optional[str]:
        q = query.lower()
        for full in sorted(self.known["full_names"], key=len, reverse=True):
            if re.search(rf"\b{re.escape(full)}\b", q):
                return full
        for first in self.known["unique_first"]:
            if re.search(rf"\b{re.escape(first)}\b", q):
                cid = self.known["unique_first"][first]
                return next(n for n, i in self.known["full_names"].items() if i == cid)
        return None

    def extract_entities(self, query: str) -> Entities:
        q = query.lower()
        ent = Entities()
        lo, hi = self.known["order_range"]

        cid = self.extract_customer_id(query)
        if cid is not None and 1 <= cid <= self.known["max_customer"]:
            ent.customer_id = cid
        q_wo_customer = re.sub(r"\bcustomer\s*(?:#|id|number|no\.?)?\s*\d{1,4}\b", " ", query,
                               flags=re.IGNORECASE)
        oid = self.extract_order_id(q_wo_customer)
        if oid is not None and lo <= oid <= hi:
            ent.order_id = oid
        if ent.customer_id is None:
            ent.customer_name = self.extract_customer_name(query)

        for name in sorted(self.known["products"], key=len, reverse=True):
            if name.lower() in q:
                ent.product = name
                break
        if ent.product is None:  # "the keyboard" -> Mechanical Keyboard, if unambiguous
            words = {}
            for name in self.known["products"]:
                last = name.lower().split()[-1]
                words.setdefault(last, []).append(name)
            for word, names in words.items():
                if len(names) == 1 and re.search(rf"\b{re.escape(word)}s?\b", q):
                    ent.product = names[0]
                    break

        for cat in self.known["categories"]:
            if re.search(rf"\b{re.escape(cat.lower())}\b", q):
                ent.category = cat
        # "placed" is usually the verb ("orders were placed in March", "has customer 5 placed"),
        # so it only counts as the Placed status in status-like phrasing
        placed_status = re.search(r"\b(?:status\s+|still\s+(?:just\s+)?|just\s+|are\s+(?:still\s+)?"
                                  r"|currently\s+|all\s+)placed\b|\bplaced\s+orders?\b", q) \
            or re.search(r"\bPlaced\b", query)
        q_status = q if placed_status else re.sub(r"\bplaced\b", " ", q)
        for word, status in STATUS_WORDS.items():
            if re.search(rf"\b{word}\b", q_status):
                ent.status = status
                break
        year = re.search(r"\b(20\d{2})\b", q)
        if year and not (ent.order_id and str(ent.order_id) == year.group(1)):
            ent.year = int(year.group(1))
        for i, m in enumerate(MONTHS):
            if re.search(rf"\b{m}\b", q):
                ent.month = i + 1
                break
        return ent

    # ------------------------------------------------------------------
    # Intent detection
    # ------------------------------------------------------------------

    @staticmethod
    def _has(q: str, *patterns: str) -> bool:
        return any(re.search(p, q) for p in patterns)

    def detect_intent(self, query: str, ent: Entities) -> Optional[str]:
        q = query.lower()
        counting = self._has(q, r"\bhow many\b", r"\bcount\b", r"\bnumber of\b", r"order count")
        spending = self._has(q, r"\bspent\b", r"\bspend\b", r"\btotal\b", r"\brevenue\b")
        about_customer = ent.customer_id is not None or ent.customer_name is not None

        if ent.order_id is not None and not about_customer:
            return "order_details"
        if about_customer:
            if self._has(q, r"\bemail\b", r"\bcity\b", r"\blive\b", r"\bcontact\b", r"\bjoined\b"):
                return "customer_profile"
            if counting:
                return "customer_order_count"
            if spending:
                return "customer_total_spent"
            if self._has(q, r"\blargest\b", r"\bbiggest\b", r"\bmost expensive\b"):
                return "customer_largest_order"
            if self._has(q, r"\blast\b", r"\blatest\b", r"\bmost recent\b", r"\bnewest\b"):
                return "customer_last_order"
            return "customer_orders"
        if self._has(q, r"\baverage\b", r"\bmean\b") and "order" in q:
            return "average_order_value"
        if self._has(q, r"how many customers", r"number of customers", r"customers (do we have|on file)"):
            return "count_customers"
        if self._has(q, r"most expensive", r"\bdearest\b", r"priciest"):
            return "most_expensive_product"
        if self._has(q, r"best[- ]selling", r"sells? the most", r"\btop\b.*\bproducts?\b",
                     r"most popular", r"sell the most", r"\bsold the most\b", r"most of"):
            return "top_products"
        if ent.product and counting:
            return "product_order_count"
        if ent.product:
            return "product_price"
        if ent.category:
            return "category_products"
        if ent.month:  # "orders placed in March": month wins over the verb "placed"
            return "orders_in_month_count" if counting else "orders_in_month"
        if ent.status:
            return "orders_by_status_count" if counting else "orders_by_status"
        if counting and "order" in q:
            return "order_count"
        if self._has(q, r"\brecent\b", r"\blatest\b", r"\blast \d+\b", r"\blast (five|ten)\b",
                     r"came in", r"newest"):
            return "recent_orders"
        return None

    # ------------------------------------------------------------------
    # Templates
    # ------------------------------------------------------------------

    def _limit(self, query: str, default: int = 5) -> int:
        words = {"three": 3, "five": 5, "ten": 10}
        m = re.search(r"\b(?:top|last|recent)\s+(\d{1,2}|three|five|ten)\b", query.lower())
        if not m:
            return default
        n = words.get(m.group(1)) or int(m.group(1))
        return max(1, min(n, self.cfg.sql.max_rows_returned))

    def _customer_clause(self, ent: Entities) -> Tuple[str, Tuple]:
        if ent.customer_id is not None:
            return "c.customer_id = ?", (ent.customer_id,)
        return "LOWER(c.first_name || ' ' || c.last_name) = ?", (ent.customer_name,)

    def _month_range(self, month: int) -> Tuple[str, str]:
        today = self.today
        year = today.year if month <= today.month else today.year - 1
        start = date(year, month, 1)
        end = date(year + (month == 12), month % 12 + 1, 1)
        return start.isoformat(), end.isoformat()

    def build_sql(self, intent: str, ent: Entities, query: str) -> Tuple[str, Tuple, str]:
        """Return (sql, params, description) for an intent."""
        who = (f"customer {ent.customer_id}" if ent.customer_id is not None
               else f"{(ent.customer_name or '').title()}")
        if intent == "order_details":
            return (f"SELECT {ORDER_COLUMNS} {ORDER_JOINS} WHERE o.order_id = ?", (ent.order_id,),
                    f"Order {ent.order_id}")
        if intent.startswith("customer_"):
            clause, params = self._customer_clause(ent)
            live = "o.status NOT IN ('Cancelled', 'Refunded')"
            templates = {
                "customer_profile": (
                    f"SELECT c.customer_id, c.first_name || ' ' || c.last_name AS customer, c.email, "
                    f"c.city, c.joined_date FROM customers c WHERE {clause}", f"Profile of {who}"),
                "customer_order_count": (
                    f"SELECT c.first_name || ' ' || c.last_name AS customer, COUNT(o.order_id) AS orders "
                    f"FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id "
                    f"WHERE {clause} GROUP BY c.customer_id", f"Order count for {who}"),
                "customer_total_spent": (
                    f"SELECT c.first_name || ' ' || c.last_name AS customer, "
                    f"ROUND(COALESCE(SUM(CASE WHEN {live} THEN o.total END), 0), 2) AS total_spent, "
                    f"COUNT(o.order_id) AS orders FROM customers c "
                    f"LEFT JOIN orders o ON o.customer_id = c.customer_id WHERE {clause} "
                    f"GROUP BY c.customer_id", f"Total spent by {who}"),
                "customer_largest_order": (
                    f"SELECT {ORDER_COLUMNS} {ORDER_JOINS} WHERE {clause} ORDER BY o.total DESC LIMIT 1",
                    f"Largest order by {who}"),
                "customer_last_order": (
                    f"SELECT {ORDER_COLUMNS} {ORDER_JOINS} WHERE {clause} "
                    f"ORDER BY o.order_date DESC, o.order_id DESC LIMIT 1", f"Most recent order by {who}"),
                "customer_orders": (
                    f"SELECT {ORDER_COLUMNS} {ORDER_JOINS} WHERE {clause} "
                    f"ORDER BY o.order_date DESC LIMIT {self.cfg.sql.max_rows_returned}",
                    f"Orders placed by {who}"),
            }
            sql, desc = templates[intent]
            return sql, params, desc
        if intent == "product_price":
            return ("SELECT name AS product, category, price, warranty_months, final_sale "
                    "FROM products WHERE name = ?", (ent.product,), f"Price of the {ent.product}")
        if intent == "product_order_count":
            return ("SELECT p.name AS product, COUNT(o.order_id) AS orders, "
                    "COALESCE(SUM(o.quantity), 0) AS units FROM products p "
                    "LEFT JOIN orders o ON o.product_id = p.product_id WHERE p.name = ? GROUP BY p.name",
                    (ent.product,), f"Orders for the {ent.product}")
        if intent == "category_products":
            return ("SELECT name AS product, price FROM products WHERE category = ? ORDER BY price",
                    (ent.category,), f"Products in {ent.category}")
        if intent == "orders_by_status":
            return (f"SELECT {ORDER_COLUMNS} {ORDER_JOINS} WHERE o.status = ? "
                    f"ORDER BY o.order_date DESC LIMIT {self.cfg.sql.max_rows_returned}",
                    (ent.status,), f"{ent.status} orders")
        if intent == "orders_by_status_count":
            return ("SELECT status, COUNT(*) AS orders FROM orders WHERE status = ? GROUP BY status",
                    (ent.status,), f"Number of {ent.status.lower()} orders")
        if intent in ("orders_in_month", "orders_in_month_count"):
            start, end = self._month_range(ent.month)
            label = f"{MONTHS[ent.month - 1].title()} {start[:4]}"
            status = ent.status if ent.status and ent.status != "Placed" else None
            where = "o.order_date >= ? AND o.order_date < ?" + (" AND o.status = ?" if status else "")
            params = (start, end) + ((status,) if status else ())
            label = f"{status} orders in {label}" if status else f"Orders in {label}"
            if intent.endswith("count"):
                return (f"SELECT COUNT(*) AS orders, ROUND(SUM(o.total), 2) AS revenue FROM orders o "
                        f"WHERE {where}", params, label)
            return (f"SELECT {ORDER_COLUMNS} {ORDER_JOINS} WHERE {where} "
                    f"ORDER BY o.order_date LIMIT {self.cfg.sql.max_rows_returned}", params, label)
        if intent == "top_products":
            n = self._limit(query, default=5 if re.search(r"\btop\b", query.lower()) else 1)
            return (f"SELECT p.name AS product, SUM(o.quantity) AS units, COUNT(*) AS orders "
                    f"FROM orders o JOIN products p ON o.product_id = p.product_id "
                    f"WHERE o.status NOT IN ('Cancelled', 'Refunded') "
                    f"GROUP BY p.name ORDER BY units DESC, orders DESC LIMIT {n}", (),
                    "Best-selling products by units sold")
        if intent == "most_expensive_product":
            return ("SELECT name AS product, category, price FROM products ORDER BY price DESC LIMIT 1",
                    (), "Most expensive product")
        if intent == "recent_orders":
            n = self._limit(query, default=5)
            return (f"SELECT {ORDER_COLUMNS} {ORDER_JOINS} ORDER BY o.order_date DESC, "
                    f"o.order_id DESC LIMIT {n}", (), f"{n} most recent orders")
        if intent == "order_count":
            if ent.year:
                return ("SELECT COUNT(*) AS orders, ROUND(SUM(total), 2) AS revenue FROM orders "
                        "WHERE order_date >= ? AND order_date < ?",
                        (f"{ent.year}-01-01", f"{ent.year + 1}-01-01"), f"Orders placed in {ent.year}")
            return ("SELECT COUNT(*) AS orders, ROUND(SUM(total), 2) AS revenue FROM orders", (),
                    "All orders")
        if intent == "count_customers":
            return "SELECT COUNT(*) AS customers FROM customers", (), "Number of customers"
        if intent == "average_order_value":
            return ("SELECT ROUND(AVG(total), 2) AS average_order_value, COUNT(*) AS orders "
                    "FROM orders WHERE status NOT IN ('Cancelled', 'Refunded')", (),
                    "Average order value (excluding cancelled and refunded orders)")
        raise ValueError(f"Unknown intent {intent}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, sql: str, params: Tuple = (), description: str = "", intent: str = None,
                entities: Dict = None) -> SQLResult:
        try:
            outcome = self.executor.run(sql, params)
        except UnsafeQueryError as err:
            return SQLResult(query_description=description, sql_used=sql.strip(), params=params,
                             intent=intent, entities=entities or {}, error=str(err))
        return SQLResult(rows=outcome.rows, query_description=description, sql_used=" ".join(sql.split()),
                         params=params, intent=intent, entities=entities or {},
                         truncated=outcome.truncated)

    def resolve_and_query(self, query: str, llm=None) -> SQLResult:
        """Recognise the intent and entities in `query` and run the matching template.
        If nothing matches and an LLM is supplied (and allowed), let it write SQL,
        which still runs inside the sandbox."""
        ent = self.extract_entities(query)
        intent = self.detect_intent(query, ent)
        if intent is None:
            if llm is not None and self.cfg.sql.allow_llm_sql:
                return self.text_to_sql(query, llm, ent)
            return SQLResult(query_description="No structured entity recognized in query",
                             entities=ent.as_dict())
        sql, params, desc = self.build_sql(intent, ent, query)
        return self.execute(sql, params, desc, intent, ent.as_dict())

    def text_to_sql(self, query: str, llm, ent: Entities = None) -> SQLResult:
        prompt = (
            "Write one SQLite SELECT query that answers the question. Use only these tables.\n\n"
            f"{self.executor.schema()}\n\nToday's date is {self.today.isoformat()}.\n"
            f"Question: {query}\nReturn only the SQL, with no explanation."
        )
        sql = llm.generate(prompt).strip().strip("`")
        sql = re.sub(r"^sql\s*", "", sql, flags=re.IGNORECASE)
        return self.execute(sql, (), "Answer from LLM-written SQL (sandboxed)", "llm_sql",
                            (ent or Entities()).as_dict())

    def resolve_target_order(self, query: str) -> Optional[dict]:
        """The single order a hybrid (policy) question is about: an explicit order ID,
        or a customer's most recent order."""
        ent = self.extract_entities(query)
        if ent.order_id is not None:
            sql, params, _ = self.build_sql("order_details", ent, query)
        elif ent.customer_id is not None or ent.customer_name is not None:
            sql, params, _ = self.build_sql("customer_last_order", ent, query)
        else:
            return None
        rows = self.executor.run(sql, params).rows
        return rows[0] if rows else None

    # ------------------------------------------------------------------
    # Original lookup methods, kept for backwards compatibility
    # ------------------------------------------------------------------

    def lookup_order(self, order_id: int) -> SQLResult:
        ent = Entities(order_id=order_id)
        sql, params, desc = self.build_sql("order_details", ent, "")
        return self.execute(sql, params, f"Order lookup for order_id={order_id}", "order_details",
                            ent.as_dict())

    def lookup_customer_orders(self, customer_id: Optional[int] = None,
                               customer_name: Optional[str] = None, limit: int = 10) -> SQLResult:
        if customer_id is None and customer_name is None:
            return SQLResult(query_description="No customer identifier found")
        ent = Entities(customer_id=customer_id, customer_name=customer_name)
        sql, params, desc = self.build_sql("customer_orders", ent, "")
        return self.execute(sql, params, desc, "customer_orders", ent.as_dict())

    def lookup_product(self, product_name_fragment: str) -> SQLResult:
        sql = "SELECT product_id, name, category, price FROM products WHERE LOWER(name) LIKE ?"
        return self.execute(sql, (f"%{product_name_fragment.lower()}%",),
                            f"Product lookup for '{product_name_fragment}'", "product_price")

    def lookup_orders_by_status(self, status: str, limit: int = 10) -> SQLResult:
        ent = Entities(status=STATUS_WORDS.get(status.lower(), status.title()))
        sql, params, desc = self.build_sql("orders_by_status", ent, "")
        return self.execute(sql, params, desc, "orders_by_status", ent.as_dict())
