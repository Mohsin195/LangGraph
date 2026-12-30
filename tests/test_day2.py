"""Day 2 tests. They need the database running, but no OpenAI key: a fake LLM returns
the queries we choose, so we can force each path through the graph.

Run: python -m pytest -q
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
import sql_tools  # noqa: E402
from day2_sql_agent import Route, build_graph  # noqa: E402

GOOD = "SELECT count(*) AS orders FROM orders"
BAD_COLUMN = "SELECT sum(total_amount) FROM orders"


class FakeLLM:
    def __init__(self, *queries, route="data"):
        self.queries, self.route, self.prompts = list(queries), route, []

    def with_structured_output(self, schema):
        def invoke(prompt):
            if schema is Route:
                return Route(route=self.route)
            self.prompts.append(prompt)
            return schema(sql=self.queries.pop(0))
        return SimpleNamespace(invoke=invoke)

    def invoke(self, prompt):
        return SimpleNamespace(text="final answer")


@pytest.mark.parametrize("sql", [
    GOOD,
    GOOD + ";",
    "WITH m AS (SELECT order_date FROM orders) SELECT count(*) FROM m",
    "SELECT 1 FROM orders UNION SELECT 2 FROM returns",
    "SELECT * FROM returns WHERE reason = 'delete; drop table orders'",
    "SELECT d FROM generate_series(DATE '2026-01-01', DATE '2026-03-01', INTERVAL '1 month') AS d",
    "SELECT * FROM public.orders",
])
def test_safe_queries_pass(sql):
    assert sql_tools.check_sql(sql) is None
    assert "error" not in sql_tools.run_sql(sql)


@pytest.mark.parametrize("sql", [
    "DELETE FROM returns",
    "DROP TABLE orders",
    "UPDATE products SET unit_price = 0",
    "SELECT 1; DELETE FROM returns",
    "WITH gone AS (DELETE FROM returns RETURNING *) SELECT * FROM gone",
    "SELECT * INTO copied FROM orders",
    "SELECT * FROM orders FOR UPDATE",
    "SELECT pg_sleep(60)",
    "SELECT pg_catalog.pg_sleep(60)",
    "SELECT set_config('statement_timeout', '0', false)",
    "SELECT query_to_xml('SELECT 1', true, true, '')",
    "SELECT * FROM pg_catalog.pg_roles",
    "SELECT * FROM pg_user",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM employees",
    "SET statement_timeout = 0",
    "COPY orders TO '/tmp/x'",
    "this is not sql",
    "",
])
def test_unsafe_queries_are_blocked(sql):
    assert sql_tools.check_sql(sql)


def test_database_blocks_writes_even_without_the_check():
    assert "error" in sql_tools.run_sql("DELETE FROM returns")


def test_row_limit_and_percent_sign():
    result = sql_tools.run_sql("SELECT * FROM customers WHERE full_name LIKE '%a%'")
    assert len(result["rows"]) == sql_tools.MAX_ROWS and result["truncated"]


def test_slow_query_is_cancelled(monkeypatch):
    monkeypatch.setattr(sql_tools, "TIMEOUT_MS", 200)
    result = sql_tools.run_sql("SELECT count(*) FROM order_items a, order_items b, order_items c")
    assert "timeout" in result["error"]


def test_first_query_works():
    state = build_graph(FakeLLM(GOOD)).invoke({"question": "q"})
    assert state["attempts"] == 1 and state["answer"] == "final answer"
    assert state["result"]["rows"] == [["32347"]]


def test_database_error_is_sent_back_and_fixed():
    llm = FakeLLM(BAD_COLUMN, GOOD)
    state = build_graph(llm).invoke({"question": "q"})
    assert state["attempts"] == 2 and state["answer"] == "final answer"
    assert "total_amount" in llm.prompts[1] and "does not exist" in llm.prompts[1]


def test_blocked_query_is_sent_back_and_fixed():
    llm = FakeLLM("DELETE FROM returns", GOOD)
    state = build_graph(llm).invoke({"question": "q"})
    assert state["attempts"] == 2 and "Only read-only SELECT" in llm.prompts[1]


def test_stops_after_three_attempts():
    llm = FakeLLM(BAD_COLUMN, "DROP TABLE orders", BAD_COLUMN, GOOD)
    state = build_graph(llm).invoke({"question": "q"})
    assert state["attempts"] == 3 and len(state["failures"]) == 3
    assert "couldn't answer" in state["answer"] and llm.queries == [GOOD]


def test_demo_error_recovers():
    state = build_graph(FakeLLM(GOOD), demo_error=True).invoke({"question": "q"})
    assert state["attempts"] == 2 and state["answer"] == "final answer"


def test_chat_skips_the_database():
    state = build_graph(FakeLLM(route="chat")).invoke({"question": "Hello"})
    assert state["answer"] == "final answer" and "db_schema" not in state
