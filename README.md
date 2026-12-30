# AI Business Analyst

A multi-agent system, built with LangGraph and LangChain, that investigates business
questions across a SQL database and company documents.

**Status:** Day 2 of 7. The self-correcting SQL agent is ready.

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
```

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

## Data

Synthetic online-shop data, January 2025 to November 2026: customers, products, orders,
order items, returns, marketing spend, stockouts and support tickets. The generator uses a
fixed seed and contains a planted sales drop in March 2026 for the agents to investigate.
