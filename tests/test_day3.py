"""Day 3 tests. They need no OpenAI key and no database: a fake LLM and simple
word-matching embeddings replace the real models.
"""
import re
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
import doc_tools  # noqa: E402
from day3_rag_agent import Answer, Grade, Query, build_graph  # noqa: E402

RETURNS = "returns_policy_2026#1"
QUESTION = "returns policy 2026 return period"


class WordEmbeddings(Embeddings):
    """Counts words, so texts that share words are close together."""

    def embed_query(self, text):
        vector = [0.01] * 512
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % 512] += 1
        size = sum(v * v for v in vector) ** 0.5
        return [v / size for v in vector]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


@pytest.fixture(scope="module")
def store():
    store = Chroma("test_docs", WordEmbeddings())
    doc_tools.build_index(store)
    return store


class FakeLLM:
    """Returns the prepared replies for each schema, in order."""

    def __init__(self, grades, answers=(), queries=()):
        self.replies = {Grade: list(grades), Answer: list(answers), Query: list(queries)}
        self.prompts = {Grade: [], Answer: [], Query: []}

    def with_structured_output(self, schema):
        def invoke(prompt):
            self.prompts[schema].append(prompt)
            return self.replies[schema].pop(0)
        return SimpleNamespace(invoke=invoke)


def grade(*sources):
    return Grade(relevant_sources=list(sources))


def reply(*sources, text="30 days"):
    return Answer(answer=text, sources=list(sources))


def test_every_chunk_shows_its_title_and_status():
    chunks = doc_tools.load_chunks()
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.metadata["title"] in c.page_content and c.metadata["status"] in c.page_content
               for c in chunks)


def test_expected_chunks_exist():
    assert {source for _, source in doc_tools.RETRIEVAL_CASES} <= {
        chunk.id for chunk in doc_tools.load_chunks()}


def test_search_returns_whole_documents(store, monkeypatch):
    """Matching one chunk must also bring the chunks beside it, in order."""
    monkeypatch.setattr(doc_tools, "TOP_K", 1)
    found = [p["source"] for p in doc_tools.search(store, "low-stock alert employee left the company")]
    assert found == [f"inventory_incident_march_2026#{n}" for n in range(1, 5)]


def test_rebuilding_does_not_duplicate(store):
    count = doc_tools.build_index(store)
    assert len(store.get()["ids"]) == count


def test_empty_index_gives_a_clear_error():
    with pytest.raises(RuntimeError, match="doc_tools.py"):
        doc_tools.search(Chroma("empty", WordEmbeddings()), "anything")


def test_answer_with_source(store):
    llm = FakeLLM([grade(RETURNS)], [reply(RETURNS)])
    state = build_graph(llm, store).invoke({"question": QUESTION})
    assert state["found"] and state["sources"] == [RETURNS] and state["rewrites"] == 0


def test_only_relevant_passages_reach_the_answer(store):
    llm = FakeLLM([grade(RETURNS)], [reply(RETURNS)])
    build_graph(llm, store).invoke({"question": QUESTION})
    assert "30 days" in llm.prompts[Answer][0] and "14 days" not in llm.prompts[Answer][0]


def test_rewrites_the_query_when_nothing_is_relevant(store):
    llm = FakeLLM([grade(), grade(RETURNS)], [reply(RETURNS)], [Query(query=QUESTION)])
    state = build_graph(llm, store).invoke({"question": "send stuff back?"})
    assert state["found"] and state["rewrites"] == 1 and state["query"] == QUESTION


def test_not_found_after_one_rewrite(store):
    llm = FakeLLM([grade(), grade()], queries=[Query(query="maternity leave")])
    state = build_graph(llm, store).invoke({"question": "parental leave?"})
    assert not state["found"] and "couldn't find" in state["answer"]
    assert llm.prompts[Answer] == []


def test_invented_source_is_removed(store):
    llm = FakeLLM([grade(RETURNS)], [reply(RETURNS, "secret_report#1")])
    assert build_graph(llm, store).invoke({"question": QUESTION})["sources"] == [RETURNS]


@pytest.mark.parametrize("bad", [reply("secret_report#1"), reply()])
def test_answer_without_valid_evidence_is_rejected(store, bad):
    state = build_graph(FakeLLM([grade(RETURNS)], [bad]), store).invoke({"question": QUESTION})
    assert not state["found"] and state["sources"] == [] and "30 days" not in state["answer"]


def test_not_confirmed_is_kept_as_an_answer(store):
    source = "logistics_report_march_2026#3"
    llm = FakeLLM([grade(source)], [reply(source, text="Not confirmed.")])
    state = build_graph(llm, store).invoke({"question": "Did late deliveries cause the sales drop?"})
    assert state["found"] and state["answer"] == "Not confirmed." and state["sources"] == [source]


def test_document_named_in_the_question_is_always_returned(store, monkeypatch):
    """From a real run: the budget memo was named, but other documents filled the results."""
    monkeypatch.setattr(doc_tools, "TOP_K", 1)
    found = [p["source"] for p in doc_tools.search(
        store, "Late deliveries in the North and the new carrier: check Logistics report, March "
               "2026 and Paid Social budget change for March 2026 (2026-02-24)")]
    assert "logistics_report_march_2026#2" in found
    assert "marketing_budget_memo_feb_2026#2" in found
