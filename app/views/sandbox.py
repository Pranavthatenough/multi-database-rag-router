"""SQL sandbox: try to break the database and see which safety layer stops you."""

import html
import time

import pandas as pd
import streamlit as st

from app import ui
from src.sql_safety import SafeSQLExecutor, UnsafeQueryError

pipe = ui.pipeline()
executor = SafeSQLExecutor(pipe.cfg.paths.sqlite_path, timeout_ms=pipe.cfg.sql.timeout_ms, max_rows=25)

st.title("Try to break the database")
ui.lede("Every query the router runs, including SQL an LLM writes, goes through the same read-only "
        "sandbox. Paste anything here and see whether it runs and, if not, which layer stopped it.")

PRESETS = {
    "Safe: orders per status": "SELECT status, COUNT(*) AS orders FROM orders GROUP BY status ORDER BY orders DESC",
    "Safe: top customers": ("SELECT c.first_name || ' ' || c.last_name AS customer, ROUND(SUM(o.total), 2) AS spent "
                            "FROM orders o JOIN customers c USING (customer_id) GROUP BY customer_id "
                            "ORDER BY spent DESC LIMIT 5"),
    "Delete everything": "DELETE FROM orders",
    "Sneaky second statement": "SELECT * FROM orders WHERE order_id = 1023; DROP TABLE customers",
    "Read the schema with PRAGMA": "SELECT * FROM pragma_table_info('customers')",
    "Load a native extension": "SELECT load_extension('/tmp/evil.so')",
    "Never-ending query": "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT MAX(n) FROM r",
    "Dump the whole table": "SELECT * FROM orders",
}


def load_preset():
    choice = st.session_state.get("preset")
    if choice:
        st.session_state["sql"] = PRESETS[choice]


st.pills("Examples", list(PRESETS), key="preset", on_change=load_preset)
if "sql" not in st.session_state:
    st.session_state["sql"] = PRESETS["Delete everything"]
sql = st.text_area("SQL", key="sql", height=110)
run = st.button("Run in sandbox", type="primary", icon=":material/play_arrow:")

LAYERS = [
    ("static", "One statement, and it must be a SELECT", "Checked before SQLite ever sees the query."),
    ("readonly", "Read-only connection", "The database file is opened with mode=ro, so SQLite refuses writes."),
    ("authorizer", "Authorizer allow-list", "SQLite asks permission for every action: only reads and an "
                                             "allow-list of functions pass. PRAGMA, ATTACH and load_extension do not."),
    ("timeout", f"{executor.timeout_ms} ms time limit", "A progress handler aborts queries that run too long."),
    ("rowcap", f"{executor.max_rows}-row cap", "At most this many rows come back."),
]

if run and sql.strip():
    start = time.perf_counter()
    hit, rows, truncated, message = None, [], False, ""
    try:
        outcome = executor.run(sql)
        rows, truncated = outcome.rows, outcome.truncated
        hit = "rowcap" if truncated else None
    except UnsafeQueryError as err:
        message = str(err)
        hit = ("timeout" if "time limit" in message else
               "authorizer" if "not authorized" in message else
               "readonly" if "readonly" in message else "static")
    except Exception as err:  # syntax errors and the like
        message = f"SQLite error: {err}"
    elapsed = (time.perf_counter() - start) * 1000

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        st.markdown("#### Safety layers")
        for key, title, detail in LAYERS:
            state = "hit" if key == hit and key != "rowcap" else ("pass" if key == "rowcap" and hit == "rowcap" else "")
            mark = " (stopped it)" if state == "hit" else (" (applied)" if state == "pass" else "")
            st.markdown(f'<div class="layer {state}"><strong>{html.escape(title)}{mark}</strong><br>'
                        f'<span class="note">{html.escape(detail)}</span></div>', unsafe_allow_html=True)
    with right:
        if hit and hit != "rowcap":
            st.markdown("#### Blocked")
            st.error(message, icon=":material/block:")
        elif message:
            st.markdown("#### Not a valid query")
            st.warning(message, icon=":material/error:")
        else:
            st.markdown(f"#### Ran safely: {len(rows)} row{'s' * (len(rows) != 1)}"
                        f"{' (capped)' if truncated else ''}")
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        n = executor.run("SELECT COUNT(*) AS n FROM orders").rows[0]["n"]
        ui.note(f"Finished in {elapsed:.1f} ms. The orders table still has {n} rows.")
