"""Database tools for the SQL agent: describe the schema, check a query, run a query.

There is no LLM in this file. These are the safety rules, so they are plain code
that behaves the same way every time and can be tested without an API key.
"""
import os
from functools import lru_cache

import sqlglot
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import DBAPIError
from sqlglot import exp

MAX_ROWS = 50        # rows sent back to the LLM
TIMEOUT_MS = 5000    # a query is cancelled after 5 seconds

# Facts the LLM cannot guess from table and column names alone
BUSINESS_NOTES = """\
- Revenue = SUM(quantity * unit_price * (1 - discount)), using order_items.unit_price.
  This is the only definition of revenue or sales, also when a question says "net revenue".
  Never subtract returns from it. If a question asks about returns, show them separately.
- order_items.discount is a fraction: 0.10 means 10% off.
- An order is late when delivered_date > promised_date."""

BLOCKED_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop,
                 exp.Alter, exp.Command, exp.Into, exp.Lock)
BLOCKED_FUNCTIONS = ("pg_", "lo_", "dblink", "set_config", "current_setting",
                     "query_to_xml", "database_to_xml", "table_to_xml", "schema_to_xml")


@lru_cache
def get_engine():
    """Always the read-only login, never the admin one."""
    return create_engine(os.environ["AGENT_DB_URL"])


@lru_cache
def allowed_tables() -> frozenset[str]:
    return frozenset(inspect(get_engine()).get_table_names())


@lru_cache
def describe_schema() -> str:
    """Tables, column types, links between tables and the values of short text columns.

    The values matter: without them the LLM may filter on 'paid social' and get
    zero rows, because the data says 'Paid Social'.
    """
    inspector = inspect(get_engine())
    lines = []
    with get_engine().connect() as conn:
        for table in sorted(allowed_tables()):
            lines.append(f"\n{table}")
            links = {fk["constrained_columns"][0]: fk["referred_table"]
                     for fk in inspector.get_foreign_keys(table)}
            for column in inspector.get_columns(table):
                name, kind = column["name"], str(column["type"])
                note = f" -> {links[name]}" if name in links else ""
                if kind == "TEXT":
                    values = conn.execute(text(
                        f"SELECT DISTINCT {name} FROM {table} ORDER BY 1 LIMIT 13")).scalars().all()
                    if len(values) <= 12:
                        note += f" values: {', '.join(values)}"
                lines.append(f"  {name} {kind}{note}")
        first, last = conn.execute(text("SELECT min(order_date), max(order_date) FROM orders")).one()
    return (f"Tables:{chr(10).join(lines)}\n\nOrders run from {first} to {last}.\n"
            f"Rules:\n{BUSINESS_NOTES}")


def check_sql(sql: str) -> str | None:
    """Return the reason a query is not allowed, or None if it is safe to run.

    The query is parsed into a tree rather than searched for words like "delete",
    so a harmless value such as 'deleted' passes and a DELETE hidden in a WITH fails.
    """
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.SqlglotError as error:
        return f"Could not parse the SQL: {str(error).splitlines()[0]}"

    if len(statements) != 1:
        return "Write exactly one SQL statement."
    tree = statements[0]
    if not isinstance(tree, exp.Query) or tree.find(*BLOCKED_NODES):
        return "Only read-only SELECT queries are allowed."

    for function in tree.find_all(exp.Func):
        name = (function.name if isinstance(function, exp.Anonymous) else function.sql_name()).lower()
        if name.startswith(BLOCKED_FUNCTIONS):
            return f"The function {name} is not allowed."

    cte_names = {cte.alias.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if not name:
            continue  # a function used as a table, such as generate_series
        if table.db.lower() not in ("", "public") or name.startswith("pg_"):
            return f"The table {table.sql()} is not allowed."
        if name not in allowed_tables() | cte_names:
            return f"Unknown table {name}. Use only: {', '.join(sorted(allowed_tables()))}."
    return None


def run_sql(sql: str) -> dict:
    """Run a checked query. Returns columns and rows, or the database error as text.

    Errors in the SQL are returned so the LLM can fix them. A database that is not
    running still raises, because rewriting the query cannot fix that.
    """
    with get_engine().connect() as conn:
        conn = conn.execution_options(postgresql_readonly=True)
        conn.exec_driver_sql(f"SET LOCAL statement_timeout = {TIMEOUT_MS}")
        try:
            # stream_results fetches rows in small batches instead of loading them all
            result = conn.exec_driver_sql(sql, execution_options={
                "stream_results": True, "no_parameters": True})
            rows = result.fetchmany(MAX_ROWS + 1)  # one extra shows whether more exist
        except DBAPIError as error:
            if error.connection_invalidated:
                raise
            details = error.orig.diag
            hint = f" Hint: {details.message_hint}" if details.message_hint else ""
            return {"error": f"{details.message_primary or error.orig}{hint}"}
        return {"columns": list(result.keys()),
                "rows": [[str(value) for value in row] for row in rows[:MAX_ROWS]],
                "truncated": len(rows) > MAX_ROWS}
