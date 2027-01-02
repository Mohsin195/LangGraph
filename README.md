# AI Business Analyst

A multi-agent system, built with LangGraph and LangChain, that investigates business
questions across a SQL database and company documents.

**Status:** Day 4 of 7. A planner now runs the SQL agent and the RAG agent together.

## Setup

Requires Python 3.11+ and Docker.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# add your OpenAI key to .env

docker compose up -d
python db/seed.py                # create and fill the database
python db/verify.py              # check the data
python -m pytest -q              # run the tests (no OpenAI key needed)
python app/day2_sql_agent.py     # run the SQL agent
python app/doc_tools.py          # build the document index and measure search
python app/day3_rag_agent.py     # run the RAG agent
python app/day4_analyst.py       # run the full investigation
```

## Planner

```mermaid
graph LR
    planner -- data steps --> sql_agent --> planner
    planner -- document steps --> docs_agent --> planner
    planner -- no more steps --> combine
    planner -- unrelated question --> decline
```

The planner splits a question into steps and runs them in parallel, one agent per step. It then
reads the findings and can plan one follow-up round. The final report gives a verdict for each
possible cause, and code removes any claim that does not point to a real, successful finding.

## Self-correcting SQL agent

```mermaid
graph LR
    router -- chat --> chat
    router -- data --> load_schema --> write_sql --> check_sql
    check_sql -- ok --> run_sql
    run_sql -- ok --> answer
    check_sql -- error --> write_sql
    run_sql -- error --> write_sql
    check_sql -- 3 failures --> give_up
    run_sql -- 3 failures --> give_up
```

When a query fails, the query and its error go back to the LLM, which tries again up to
3 attempts in total. To watch it recover from a query broken on purpose:

```bash
python app/day2_sql_agent.py --demo-error
```

**Safety layers**
1. The query is parsed, and only a single `SELECT` on known tables is allowed.
2. It runs with a read-only database login, in a read-only transaction.
3. It is cancelled after 5 seconds, and at most 50 rows go back to the LLM.

## RAG agent

```mermaid
graph LR
    retrieve --> grade
    grade -- relevant --> answer --> check_sources
    grade -- nothing relevant --> rewrite --> retrieve
    grade -- still nothing --> not_found
    check_sources -- no valid source --> not_found
```

It matches small chunks of the documents in `docs/`, reads the whole documents they came from,
keeps only the relevant passages, and answers with sources. If the search finds nothing useful, it rewrites the query once. Plain code then
removes any source the model was not given, and an answer without a valid source is rejected.

The documents are synthetic. They include an outdated policy and unverified opinions, to test
whether the agent can tell them from confirmed facts.

## Data

Synthetic online-shop data, January 2025 to November 2026: customers, products, orders,
order items, returns, marketing spend, stockouts and support tickets. The generator uses a
fixed seed and contains a planted sales drop in March 2026 for the agents to investigate.
