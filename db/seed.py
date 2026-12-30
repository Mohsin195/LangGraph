"""Create the shop database and fill it with realistic sample data.

The data is random but repeatable (fixed seed), with a story planted in March 2026:
  1. Two best-selling Electronics products are out of stock (5-26 March).
  2. Paid Social ad spend is cut by about 70% for the month.
  3. Deliveries in the North region run late, raising returns and tickets.
1 and 2 cause the revenue drop. 3 happens at the same time but does not reduce orders:
it is a trap, so the critic agent has a wrong conclusion to catch.
"""
import os
import random
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()
rng = random.Random(42)

START, END = date(2025, 1, 1), date(2026, 11, 30)
STOCKOUT_START, STOCKOUT_END = date(2026, 3, 5), date(2026, 3, 26)
STOCKOUT_PRODUCTS = {1, 2}

CATALOG = {
    "Electronics": [("Wireless Earbuds Pro", 129), ("Smart Watch S2", 199),
                    ("Bluetooth Speaker", 59), ("Power Bank 20K", 39),
                    ("USB-C Hub", 45), ("Webcam HD", 69)],
    "Home": [("Air Fryer", 99), ("Desk Lamp", 35), ("Coffee Maker", 79),
             ("Vacuum Flask", 25), ("Bedsheet Set", 49), ("Wall Clock", 22)],
    "Fashion": [("Running Shoes", 85), ("Denim Jacket", 75), ("Backpack", 55),
                ("Sunglasses", 40), ("Cotton T-Shirt", 18), ("Leather Belt", 28)],
    "Beauty": [("Face Serum", 32), ("Hair Dryer", 48), ("Perfume 50ml", 65),
               ("Sunscreen SPF50", 19), ("Beard Trimmer", 42), ("Gift Set", 58)],
    "Sports": [("Yoga Mat", 29), ("Dumbbell Set", 89), ("Cricket Bat", 95),
               ("Football", 27), ("Resistance Bands", 21), ("Water Bottle", 16)],
}
CHANNELS = {"Organic": 0.32, "Email": 0.16, "Paid Search": 0.24, "Paid Social": 0.28}
DAILY_SPEND = {"Email": 40, "Paid Search": 320, "Paid Social": 380}
REGIONS = {"North": 0.30, "South": 0.27, "East": 0.23, "West": 0.20}
SEASON = {1: .95, 2: 1.0, 3: 1.02, 4: 1.0, 5: 1.0, 6: .97,
          7: .96, 8: 1.0, 9: 1.02, 10: 1.05, 11: 1.25, 12: 1.3}
FIRST = "Ali Sara Omar Ayesha Bilal Hina Usman Zara John Emma David Maria Chen Priya Lucas Nora".split()
LAST = "Khan Ahmed Malik Smith Brown Garcia Lee Patel Silva Hassan Wilson Raza Martin Shah".split()


def pick(weights: dict) -> str:
    return rng.choices(list(weights), list(weights.values()))[0]


def is_march_dip(day: date) -> bool:
    return day.year == 2026 and day.month == 3


def build() -> dict[str, list[dict]]:
    t = {name: [] for name in ("customers", "products", "orders", "order_items",
                               "returns", "marketing_spend", "stockouts", "support_tickets")}

    for cid in range(1, 3001):
        # 40% existed before the data starts; the rest signed up along the way
        signup = (START - timedelta(days=rng.randint(1, 500)) if rng.random() < 0.4
                  else START + timedelta(days=rng.randint(0, (END - START).days - 30)))
        t["customers"].append(dict(customer_id=cid, full_name=f"{rng.choice(FIRST)} {rng.choice(LAST)}",
                                   region=pick(REGIONS), segment=pick({"Consumer": .8, "Business": .2}),
                                   signup_date=signup))
    by_signup = sorted(t["customers"], key=lambda c: c["signup_date"])

    pid, weights = 0, {}
    for category, items in CATALOG.items():
        for name, price in items:
            pid += 1
            t["products"].append(dict(product_id=pid, product_name=name, category=category,
                                      unit_price=price, unit_cost=round(price * rng.uniform(.5, .7), 2)))
            weights[pid] = 5.0 if pid in STOCKOUT_PRODUCTS else rng.uniform(.7, 1.5)
    price_of = {p["product_id"]: p["unit_price"] for p in t["products"]}

    for i, p in enumerate(sorted(STOCKOUT_PRODUCTS), 1):
        t["stockouts"].append(dict(stockout_id=i, product_id=p,
                                   start_date=STOCKOUT_START, end_date=STOCKOUT_END))
    # A small, unrelated stockout so March is not the only entry
    t["stockouts"].append(dict(stockout_id=3, product_id=22,
                               start_date=date(2025, 8, 10), end_date=date(2025, 8, 14)))

    def add_ticket(customer_id, day, topic):
        if day <= END:
            t["support_tickets"].append(dict(ticket_id=len(t["support_tickets"]) + 1,
                                             customer_id=customer_id, created_date=day, topic=topic))

    eligible = 0
    for n in range((END - START).days + 1):
        day = START + timedelta(days=n)
        dip = is_march_dip(day)
        while eligible < len(by_signup) and by_signup[eligible]["signup_date"] <= day:
            eligible += 1

        for channel, base in DAILY_SPEND.items():
            cut = 0.3 if dip and channel == "Paid Social" else 1.0
            t["marketing_spend"].append(dict(spend_date=day, channel=channel,
                                             amount=round(base * cut * rng.uniform(.9, 1.1), 2)))

        out_today = {s["product_id"] for s in t["stockouts"] if s["start_date"] <= day <= s["end_date"]}
        demand = 38 * (1 + 0.15 * n / 365) * SEASON[day.month] * (1.15 if day.weekday() >= 5 else 1)
        for _ in range(round(demand * rng.uniform(.9, 1.1))):
            channel = pick(CHANNELS)
            if dip and channel == "Paid Social" and rng.random() < 0.55:
                continue  # fewer ads, so this shopper never arrives
            customer = by_signup[rng.randrange(eligible)]

            basket = set()
            for _ in range(rng.choices([1, 2, 3], [.6, .28, .12])[0]):
                product = rng.choices(list(weights), list(weights.values()))[0]
                if product not in out_today:
                    basket.add(product)
                elif rng.random() < 0.10:
                    add_ticket(customer["customer_id"], day, "Out of stock")
            if not basket:
                continue  # everything they wanted was out of stock

            oid = len(t["orders"]) + 1
            promised = day + timedelta(days=4)
            late = rng.random() < (0.55 if dip and customer["region"] == "North" else 0.07)
            delivered = promised + timedelta(days=rng.randint(2, 8) if late else -rng.randint(0, 2))
            t["orders"].append(dict(order_id=oid, customer_id=customer["customer_id"], order_date=day,
                                    channel=channel, promised_date=promised, delivered_date=delivered))
            if late and rng.random() < 0.35:
                add_ticket(customer["customer_id"], promised + timedelta(days=1), "Late delivery")
            if rng.random() < 0.03:
                add_ticket(customer["customer_id"], day, rng.choice(["Billing", "Product question"]))

            for product in sorted(basket):
                iid = len(t["order_items"]) + 1
                t["order_items"].append(dict(order_item_id=iid, order_id=oid, product_id=product,
                                             quantity=rng.choices([1, 2, 3], [.8, .15, .05])[0],
                                             unit_price=price_of[product],
                                             discount=rng.choices([0, .1, .2], [.75, .18, .07])[0]))
                if rng.random() < (0.16 if late else 0.04):
                    returned = delivered + timedelta(days=rng.randint(1, 10))
                    if returned <= END:
                        reason = "Arrived late" if late else rng.choice(
                            ["Defective", "Changed mind", "Not as described"])
                        t["returns"].append(dict(return_id=len(t["returns"]) + 1, order_item_id=iid,
                                                 return_date=returned, reason=reason))
    return t


def main():
    engine = create_engine(os.environ["ADMIN_DB_URL"])
    tables = build()
    schema = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.connection.driver_connection.execute(schema)  # psycopg runs many statements at once
        for name, rows in tables.items():
            cols = list(rows[0])
            sql = f"INSERT INTO {name} ({', '.join(cols)}) VALUES ({', '.join(':' + c for c in cols)})"
            conn.execute(text(sql), rows)
            print(f"{name:<16} {len(rows):>7,} rows")
    print("Database ready.")


if __name__ == "__main__":
    main()
