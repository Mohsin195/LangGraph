"""Day 1: a first LangGraph app with state, nodes and a conditional edge.

    START -> router --data--> load_schema -> explain -> END
                    --chat--> chat -------------------> END

It does not run SQL yet. It picks a path and explains which tables would help.
Day 2 replaces `explain` with a real SQL agent.
"""
import os
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, inspect

load_dotenv(override=True)


class State(TypedDict, total=False):
    """The shared memory. Each node reads it and returns only what it changes."""
    question: str
    route: str
    db_schema: str
    answer: str


class Route(BaseModel):
    """Structured output: forces the LLM to choose one of two values."""
    route: Literal["data", "chat"] = Field(
        description="'data' if company data is needed to answer, otherwise 'chat'")


def get_llm():
    return ChatOpenAI(model=os.environ["OPENAI_MODEL"], use_responses_api=True)


def build_graph(llm=None):
    llm = llm or get_llm()

    def router(state: State) -> State:
        result = llm.with_structured_output(Route).invoke(
            "You route questions for an online shop's business analyst.\n"
            f"Question: {state['question']}")
        return {"route": result.route}

    def load_schema(state: State) -> State:
        inspector = inspect(create_engine(os.environ["AGENT_DB_URL"]))
        lines = [f"{table}({', '.join(c['name'] for c in inspector.get_columns(table))})"
                 for table in sorted(inspector.get_table_names())]
        return {"db_schema": "\n".join(lines)}

    def explain(state: State) -> State:
        reply = llm.invoke(
            "Using only this database schema, list the tables that would help answer the "
            "question and why, in at most 5 short bullets. Do not invent results.\n\n"
            f"Schema:\n{state['db_schema']}\n\nQuestion: {state['question']}")
        return {"answer": reply.text}

    def chat(state: State) -> State:
        reply = llm.invoke(f"Reply briefly and politely: {state['question']}")
        return {"answer": reply.text}

    graph = StateGraph(State)
    graph.add_node("router", router)
    graph.add_node("load_schema", load_schema)
    graph.add_node("explain", explain)
    graph.add_node("chat", chat)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", lambda s: s["route"],
                                {"data": "load_schema", "chat": "chat"})
    graph.add_edge("load_schema", "explain")
    graph.add_edge("explain", END)
    graph.add_edge("chat", END)
    return graph.compile()


if __name__ == "__main__":
    app = build_graph()
    print(app.get_graph().draw_mermaid())
    for question in ("Hello, how are you?", "Why did sales drop in March 2026?"):
        print(f"\n=== {question}")
        for step in app.stream({"question": question}, stream_mode="updates"):
            for node, update in step.items():
                print(f"[{node}] {update}")
