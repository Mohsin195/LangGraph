# AI Business Analyst

A multi-agent system, built with LangGraph and LangChain, that investigates business
questions across a SQL database and company documents.

**Status:** Day 1 of 7. Database and first LangGraph workflow are ready.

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
python app/day1_graph.py         # run the first graph
```

## Data

Synthetic online-shop data, January 2025 to November 2026: customers, products, orders,
order items, returns, marketing spend, stockouts and support tickets. The generator uses a
fixed seed and contains a planted sales drop in March 2026 for the agents to investigate.
