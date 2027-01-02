"""Day 2: a SQL agent that fixes its own mistakes.

    START -> router --chat--> chat -> END
                    --data--> load_schema -> write_sql -> check_sql -> run_sql -> answer -> END
                                                 ^            |           |
                                                 +--- error --+-----------+
                                       (after 3 failed attempts: give_up -> END)

Run it:
    python app/day2_sql_agent.py                      two sample questions
    python app/day2_sql_agent.py "Your question?"     your own question
    python app/day2_sql_agent.py --demo-error         break the first query on purpose
"""
import operator
import os
import sys
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

import sql_tools

load_dotenv(override=True)

MAX_ATTEMPTS = 3


class State(TypedDict, total=False):
    question: str
    route: str
    db_schema: str
    sql: str
    error: str | None
    result: dict
    attempts: int
    # operator.add is a reducer: new items are added to the list instead of replacing it,
    # so the LLM can see every query that already failed.
    failures: Annotated[list[str], operator.add]
    answer: str


class Route(BaseModel):
    route: Literal["data", "chat"] = Field(
        description="'data' if company data is needed to answer, otherwise 'chat'")


class SQLQuery(BaseModel):
    sql: str = Field(description="One PostgreSQL SELECT statement, with no markdown")


def get_llm():
    return ChatOpenAI(model=os.environ["OPENAI_MODEL"], use_responses_api=True)


def build_graph(llm=None, demo_error=False):
    llm = llm or get_llm()

    # ---------- nodes ----------
    def router(state: State) -> State:
        if state.get("route"):  # the planner already decided (Day 4), so skip the LLM call
            return {"route": state["route"]}
        result = llm.with_structured_output(Route).invoke(
            "You route questions for an online shop's business analyst.\n"
            f"Question: {state['question']}")
        return {"route": result.route}

    def chat(state: State) -> State:
        return {"answer": llm.invoke(f"Reply briefly and politely: {state['question']}").text}

    def load_schema(state: State) -> State:
        return {"db_schema": sql_tools.describe_schema(), "attempts": 0}

    def write_sql(state: State) -> State:
        attempt = state["attempts"] + 1
        if demo_error and attempt == 1:
            # orders has no total_amount column, so this always fails in the database
            return {"sql": "SELECT SUM(total_amount) FROM orders", "attempts": attempt}

        prompt = (
            "Write one PostgreSQL SELECT query that answers the question.\n"
            "Use only the tables and columns below. Compare with nearby periods when the "
            f"question is about a change. Return at most {sql_tools.MAX_ROWS} rows.\n\n"
            f"{state['db_schema']}\n\nQuestion: {state['question']}")
        if state.get("failures"):
            prompt += ("\n\nThese attempts failed. Fix the cause and do not repeat them:\n\n"
                       + "\n\n".join(state["failures"]))
        query = llm.with_structured_output(SQLQuery).invoke(prompt)
        return {"sql": query.sql, "attempts": attempt}

    def check_sql(state: State) -> State:
        return record(state, sql_tools.check_sql(state["sql"]))

    def run_sql(state: State) -> State:
        result = sql_tools.run_sql(state["sql"])
        if "error" in result:
            return record(state, result["error"])
        return {"result": result, "error": None}

    def record(state: State, error: str | None) -> State:
        if error is None:
            return {"error": None}
        return {"error": error, "failures": [f"SQL: {state['sql']}\nError: {error}"]}

    def answer(state: State) -> State:
        result = state["result"]
        rows = "\n".join(" | ".join(row) for row in result["rows"]) or "(no rows)"
        reply = llm.invoke(
            "Answer the question in at most 4 short sentences, using only this query result. "
            "Include the key numbers, rounded to whole numbers with commas and no currency "
            "symbol. Do not guess at causes the result does not show. If the "
            "result is empty or not enough to answer, say so.\n\n"
            f"Question: {state['question']}\n\nSQL: {state['sql']}\n\n"
            f"{' | '.join(result['columns'])}\n{rows}"
            + ("\n(More rows exist but were cut off.)" if result["truncated"] else ""))
        return {"answer": reply.text}

    def give_up(state: State) -> State:
        return {"answer": f"I couldn't answer this after {state['attempts']} attempts. "
                          f"Last error: {state['error']}"}

    # ---------- decisions ----------
    def next_step(state: State) -> str:
        """Used after check_sql and run_sql: continue, try again, or stop."""
        if state["error"] is None:
            return "ok"
        return "retry" if state["attempts"] < MAX_ATTEMPTS else "give_up"

    # ---------- graph ----------
    graph = StateGraph(State)
    for node in (router, chat, load_schema, write_sql, check_sql, run_sql, answer, give_up):
        graph.add_node(node.__name__, node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", lambda s: s["route"],
                                {"data": "load_schema", "chat": "chat"})
    graph.add_edge("load_schema", "write_sql")
    graph.add_edge("write_sql", "check_sql")
    graph.add_conditional_edges("check_sql", next_step,
                                {"ok": "run_sql", "retry": "write_sql", "give_up": "give_up"})
    graph.add_conditional_edges("run_sql", next_step,
                                {"ok": "answer", "retry": "write_sql", "give_up": "give_up"})
    for last in ("chat", "answer", "give_up"):
        graph.add_edge(last, END)
    return graph.compile()


def show(node: str, update: dict) -> None:
    """Print each step so you can watch the loop."""
    if node == "router":
        print(f"[router] {update['route']}")
    elif node == "write_sql":
        print(f"[write_sql] attempt {update['attempts']}\n{update['sql']}")
    elif node in ("check_sql", "run_sql"):
        if update["error"]:
            print(f"[{node}] FAILED: {update['error']}")
        else:
            rows = f", {len(update['result']['rows'])} rows" if "result" in update else ""
            print(f"[{node}] ok{rows}")
    elif "answer" in update:
        print(f"[{node}] {update['answer']}")
    else:
        print(f"[{node}] done")


if __name__ == "__main__":
    args = sys.argv[1:]
    demo_error = "--demo-error" in args
    questions = [a for a in args if a != "--demo-error"]
    if not questions:
        questions = ["What was total revenue in March 2026?"] if demo_error else [
            "What was the revenue for each month from January to May 2026?",
            "Which 5 products lost the most revenue in March 2026 compared with February 2026?"]

    app = build_graph(demo_error=demo_error)
    for question in questions:
        print(f"\n=== {question}")
        for step in app.stream({"question": question}, stream_mode="updates"):
            for node, update in step.items():
                show(node, update)
