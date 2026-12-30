"""Check the database, the planted March 2026 story, and the read-only login."""
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.exc import ProgrammingError

load_dotenv()
engine = create_engine(os.environ["AGENT_DB_URL"])

QUERIES = {
    "Revenue by month": """
        SELECT to_char(o.order_date, 'YYYY-MM') AS month, count(DISTINCT o.order_id) AS orders,
               round(sum(i.quantity * i.unit_price * (1 - i.discount))) AS revenue
        FROM orders o JOIN order_items i USING (order_id)
        WHERE o.order_date BETWEEN '2026-01-01' AND '2026-05-31'
        GROUP BY 1 ORDER BY 1""",
    "Cause 1: revenue of the two stocked-out products": """
        SELECT to_char(o.order_date, 'YYYY-MM') AS month,
               round(sum(i.quantity * i.unit_price * (1 - i.discount))) AS revenue
        FROM orders o JOIN order_items i USING (order_id)
        WHERE i.product_id IN (1, 2) AND o.order_date BETWEEN '2026-02-01' AND '2026-04-30'
        GROUP BY 1 ORDER BY 1""",
    "Cause 2: Paid Social spend": """
        SELECT to_char(spend_date, 'YYYY-MM') AS month, round(sum(amount)) AS spend
        FROM marketing_spend
        WHERE channel = 'Paid Social' AND spend_date BETWEEN '2026-02-01' AND '2026-04-30'
        GROUP BY 1 ORDER BY 1""",
    "The trap: % of orders delivered late, March 2026": """
        SELECT c.region, round(100.0 * avg((o.delivered_date > o.promised_date)::int), 1) AS late_pct
        FROM orders o JOIN customers c USING (customer_id)
        WHERE o.order_date BETWEEN '2026-03-01' AND '2026-03-31'
        GROUP BY 1 ORDER BY 1""",
}

with engine.connect() as conn:
    for title, sql in QUERIES.items():
        result = conn.execute(text(sql))
        print(f"\n{title}\n  " + " | ".join(result.keys()))
        for row in result:
            print("  " + " | ".join(str(v) for v in row))

try:
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM returns"))
    print("\nPROBLEM: the agent login can delete data!")
except ProgrammingError:
    print("\nRead-only login works: DELETE was blocked.")
