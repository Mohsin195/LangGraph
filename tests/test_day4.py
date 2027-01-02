"""Day 4 tests. The database must be running, but no OpenAI key is needed: the LLM and both
agents are replaced by fakes, so only the planning and combining logic is tested.
"""
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
import day2_sql_agent  # noqa: E402
from day4_analyst import MAX_STEPS, Cause, Plan, Report, Step, build_graph  # noqa: E402

SQL_OK = {"answer": "Revenue fell.", "sql": "SELECT 1",
          "result": {"columns": ["n"], "rows": [["105071"]], "truncated": False}}
SQL_FAILED = {"answer": "I couldn't answer this after 3 attempts.", "sql": "SELECT x"}
DOCS_OK = {"answer": "Customs held it.", "found": True, "sources": ["inventory#2"]}


class FakeLLM:
    def __init__(self, *plans, report=None):
        self.replies = {Plan: [Plan(steps=p) for p in plans], Report: [report]}
        self.prompts = {Plan: [], Report: []}

    def with_structured_output(self, schema):
        def invoke(prompt):
            self.prompts[schema].append(prompt)
            return self.replies[schema].pop(0)
        return SimpleNamespace(invoke=invoke)


class FakeAgent:
    def __init__(self, reply, before=lambda: None):
        self.reply, self.before, self.inputs = reply, before, []

    def invoke(self, state):
        self.inputs.append(state)
        self.before()
        return self.reply


def sql(question):
    return Step(agent="sql", question=question)


def docs(question):
    return Step(agent="docs", question=question)


def report(*findings, causes=()):
    return Report(summary="Two causes.", causes=list(causes), findings=list(findings))


def cause(*findings):
    return Cause(cause="Stockout", verdict="supported", reason="Numbers fit.", findings=list(findings))


def run(llm, sql_reply=SQL_OK, docs_reply=DOCS_OK):
    agents = FakeAgent(sql_reply), FakeAgent(docs_reply)
    return build_graph(llm, *agents).invoke({"question": "Why did sales drop?"}), *agents


def test_each_step_goes_to_the_right_agent():
    llm = FakeLLM([sql("How much?"), docs("Why?")], [], report=report("F1", "F2"))
    state, sql_agent, docs_agent = run(llm)
    assert sql_agent.inputs == [{"question": "How much?", "route": "data"}]
    assert docs_agent.inputs == [{"question": "Why?"}]
    assert sorted(f["id"] for f in state["findings"]) == ["F1", "F2"]
    assert "105071" in llm.prompts[Report][0] and "Customs" in llm.prompts[Report][0]


def test_steps_run_in_parallel():
    """Each agent waits for the other. Run one after the other, this would time out."""
    both = threading.Barrier(2, timeout=5)
    llm = FakeLLM([sql("a"), docs("b")], [], report=report("F1"))
    build_graph(llm, FakeAgent(SQL_OK, both.wait), FakeAgent(DOCS_OK, both.wait)).invoke(
        {"question": "q"})


def test_planner_sees_findings_and_follows_up():
    llm = FakeLLM([sql("a")], [docs("b")], report=report("F1", "F2"))
    state, *_ = run(llm)
    assert "Revenue fell." in llm.prompts[Plan][1]
    assert [f["id"] for f in state["findings"]] == ["F1", "F2"]


def test_stops_after_two_rounds():
    llm = FakeLLM([sql("a")], [sql("b")], [sql("c")], report=report("F1"))
    state, *_ = run(llm)
    assert len(state["findings"]) == 2 and len(llm.prompts[Plan]) == 2


def test_repeated_and_extra_steps_are_dropped():
    llm = FakeLLM([sql(f"q{n}") for n in range(9)], [sql("Q0")], report=report("F1"))
    state, *_ = run(llm)
    assert len(state["findings"]) == MAX_STEPS


def test_unrelated_question_is_declined():
    state, sql_agent, docs_agent = run(FakeLLM([]))
    assert "only investigate" in state["report"]["summary"]
    assert not sql_agent.inputs and not docs_agent.inputs


def test_invented_findings_are_removed():
    llm = FakeLLM([sql("a")], [], report=report("F1", "F9", causes=[cause("F1", "F9"), cause("F9")]))
    state, *_ = run(llm)
    assert state["report"]["findings"] == ["F1"]
    assert [c["findings"] for c in state["report"]["causes"]] == [["F1"]]


def test_failed_step_is_not_evidence():
    llm = FakeLLM([sql("a")], [], report=report("F1", causes=[cause("F1")]))
    state, *_ = run(llm, sql_reply=SQL_FAILED)
    assert "enough evidence" in state["report"]["summary"] and state["report"]["causes"] == []
    assert "FAILED" in llm.prompts[Report][0]


def test_sql_agent_skips_its_router_when_the_route_is_given():
    from test_day2 import GOOD, FakeLLM as SqlLLM
    state = day2_sql_agent.build_graph(SqlLLM(GOOD, route="chat")).invoke(
        {"question": "q", "route": "data"})
    assert state["result"]["rows"] == [["32347"]]
