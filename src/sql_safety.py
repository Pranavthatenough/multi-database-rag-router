"""
sql_safety.py
A read-only sandbox for executing SQL against the SQLite database.

Every query the project runs goes through `SafeSQLExecutor`, whether it
comes from a hand-written template or (optionally) from an LLM. Defence in
depth, so no single check has to be perfect:

1. Static check: exactly one statement, and it must start with SELECT or WITH.
2. Read-only connection: the database is opened with `mode=ro`, so SQLite
   itself refuses any write even if a check above were bypassed.
3. Authorizer: SQLite calls back for every action while compiling the
   statement; only SELECT, column reads and an allow-list of functions are
   permitted. PRAGMA, ATTACH, writes, schema changes and dangerous functions
   such as load_extension are denied before anything runs.
4. Time limit: a progress handler aborts queries that run too long
   (e.g. accidental cartesian products or deliberate slow queries).
5. Row cap: at most `max_rows` rows are returned.
"""

import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import List, Sequence

ALLOWED_FUNCTIONS = {
    "count", "sum", "avg", "min", "max", "total", "round", "abs", "lower", "upper",
    "length", "substr", "coalesce", "ifnull", "date", "julianday", "strftime",
    "printf", "trim", "group_concat", "cast", "instr", "replace", "datetime", "nullif",
}


class UnsafeQueryError(ValueError):
    """Raised when a statement is rejected before or during execution."""


@dataclass
class QueryOutcome:
    rows: List[dict] = field(default_factory=list)
    truncated: bool = False
    elapsed_ms: float = 0.0


class SafeSQLExecutor:
    def __init__(self, db_path: str, timeout_ms: int = 500, max_rows: int = 50):
        self.db_path = db_path
        self.timeout_ms = timeout_ms
        self.max_rows = max_rows

    # ---- static validation ----

    @staticmethod
    def validate(sql: str) -> str:
        """Return the cleaned statement, or raise UnsafeQueryError."""
        if not sql or not sql.strip():
            raise UnsafeQueryError("Empty query")
        cleaned = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S).strip()
        cleaned = cleaned.rstrip(";").strip()
        if ";" in cleaned:
            raise UnsafeQueryError("Only one statement is allowed")
        first = cleaned.split(None, 1)[0].upper() if cleaned else ""
        if first not in ("SELECT", "WITH"):
            raise UnsafeQueryError(f"Only SELECT queries are allowed, got {first or 'nothing'}")
        return cleaned

    # ---- runtime sandbox ----

    def _authorizer(self, action, arg1, arg2, db_name, trigger):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_FUNCTION:
            name = (arg2 or "").lower()
            return sqlite3.SQLITE_OK if name in ALLOWED_FUNCTIONS else sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_DENY

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        conn.set_authorizer(self._authorizer)
        return conn

    def run(self, sql: str, params: Sequence = ()) -> QueryOutcome:
        statement = self.validate(sql)
        conn = self._connect()
        deadline = time.perf_counter() + self.timeout_ms / 1000
        conn.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 1000)
        start = time.perf_counter()
        try:
            cursor = conn.execute(statement, tuple(params))
            fetched = cursor.fetchmany(self.max_rows + 1)
        except sqlite3.DatabaseError as err:
            message = str(err)
            if "interrupted" in message:
                raise UnsafeQueryError(f"Query exceeded the {self.timeout_ms} ms time limit") from err
            if "not authorized" in message or "readonly" in message:
                raise UnsafeQueryError(f"Blocked by the SQL sandbox: {message}") from err
            raise
        finally:
            conn.close()
        rows = [dict(r) for r in fetched[: self.max_rows]]
        return QueryOutcome(rows=rows, truncated=len(fetched) > self.max_rows,
                            elapsed_ms=(time.perf_counter() - start) * 1000)

    def schema(self) -> str:
        """CREATE statements for every table, for text-to-SQL prompts."""
        rows = self.run("SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL").rows
        return "\n".join(r["sql"] for r in rows)
