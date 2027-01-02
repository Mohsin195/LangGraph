"""Document tools for the RAG agent: load, split, store and search company documents.

Build the index and measure how well search works:
    python app/doc_tools.py
"""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).parent.parent
DOCS_DIR = ROOT / "docs"
INDEX_DIR = ROOT / "chroma_db"
TOP_K = 5            # chunks matched by each search, before adding the rest of their documents
CHUNK_SIZE = 1000    # characters; longer sections are split again


def load_chunks() -> list[Document]:
    """Split each document by its '## ' headings, so one chunk covers one topic.

    The title, date and status go inside the text of every chunk. Without them, a chunk
    that says "within 14 days" does not show that it comes from an old policy.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=100)
    chunks = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        _, header, body = path.read_text(encoding="utf-8").split("---\n", 2)
        info = dict(line.split(": ", 1) for line in header.strip().splitlines())
        label = f"{info['title']} | {info['type']} | date: {info['date']} | status: {info['status']}"
        parts = [part for section in body.split("## ")[1:] for part in splitter.split_text(section)]
        for number, part in enumerate(parts, 1):
            source = f"{path.stem}#{number}"
            chunks.append(Document(id=source, page_content=f"{label}\n{part.strip()}",
                                   metadata={"source": source, "document": path.stem, **info}))
    return chunks


def list_documents() -> str:
    """Titles only, so the planner knows what exists without reading everything."""
    info = {c.metadata["document"]: c.metadata for c in load_chunks()}
    return "\n".join(f"- {d['title']} ({d['type']}, {d['date']})" for d in info.values())


@lru_cache
def get_store() -> Chroma:
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    return Chroma("company_docs", OpenAIEmbeddings(model=model), persist_directory=str(INDEX_DIR))


def build_index(store: Chroma) -> int:
    """Rebuild from zero, so changed or deleted documents leave nothing old behind."""
    chunks = load_chunks()
    store.reset_collection()
    store.add_documents(chunks)
    return len(chunks)


def search(store: Chroma, query: str) -> list[dict]:
    """Match small chunks, then return every chunk of the documents they came from.

    A small chunk is easy to match but can miss the full story: "Customs held the shipment"
    never says "out of stock", so a question about stock may only find the chunk beside it.
    Our documents are short, so returning them whole is cheap.

    A document named by its title in the query is always included. Otherwise a query that names
    several documents can fill all its matches with chunks from only one or two of them.
    """
    matches = store.similarity_search(query, k=TOP_K)
    if not matches:
        raise RuntimeError("The document index is empty. Run: python app/doc_tools.py")
    documents = list(dict.fromkeys(doc.metadata["document"] for doc in matches))  # best first
    named = [chunk.metadata["document"] for chunk in load_chunks()
             if chunk.metadata["title"].lower() in query.lower()]
    documents = list(dict.fromkeys(documents + named))
    found = store.get(where={"document": {"$in": documents}})
    passages = [{"source": source, "text": text}
                for source, text in zip(found["ids"], found["documents"])]

    def position(passage: dict) -> tuple[int, int]:
        document, number = passage["source"].split("#")
        return documents.index(document), int(number)
    return sorted(passages, key=position)


# Questions with the exact chunk that holds the answer. Checking only the document name is too
# easy: the right document can be found while the chunk with the answer is missing.
RETRIEVAL_CASES = [
    ("Why were our two best-selling products out of stock in March 2026?",
     "inventory_incident_march_2026#2"),
    ("Why were the earbuds unavailable in March 2026?", "inventory_incident_march_2026#2"),
    ("Why did we spend less on social media ads?", "marketing_budget_memo_feb_2026#2"),
    ("What went wrong with parcels in the North?", "logistics_report_march_2026#2"),
    ("What did leaders think caused the sales drop?", "leadership_meeting_notes_april_2026#1"),
    ("How long do customers have to send an item back?", "returns_policy_2026#1"),
    ("How much stock should we keep of popular products?", "inventory_policy#1"),
    ("What were shoppers unhappy about in March?", "customer_feedback_march_2026#1"),
    ("When is an order considered late?", "shipping_policy#2"),
]


def check_retrieval(store: Chroma) -> float:
    """Hit rate: how often the chunk with the answer reaches the agent."""
    hits = 0
    for question, expected in RETRIEVAL_CASES:
        found = [p["source"] for p in search(store, question)]
        hits += expected in found
        print(f"{'ok  ' if expected in found else 'MISS'} {question}")
    return hits / len(RETRIEVAL_CASES)


if __name__ == "__main__":
    load_dotenv(override=True)
    print(f"Indexed {build_index(get_store())} chunks from {len(list(DOCS_DIR.glob('*.md')))} documents.\n")
    print(f"\nHit rate: {check_retrieval(get_store()):.0%}")
