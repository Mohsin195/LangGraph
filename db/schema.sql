DROP TABLE IF EXISTS support_tickets, returns, order_items, orders,
    stockouts, marketing_spend, products, customers CASCADE;

CREATE TABLE customers (
    customer_id  INT PRIMARY KEY,
    full_name    TEXT NOT NULL,
    region       TEXT NOT NULL,          -- North, South, East, West
    segment      TEXT NOT NULL,          -- Consumer, Business
    signup_date  DATE NOT NULL
);

CREATE TABLE products (
    product_id   INT PRIMARY KEY,
    product_name TEXT NOT NULL,
    category     TEXT NOT NULL,
    unit_price   NUMERIC(10,2) NOT NULL,
    unit_cost    NUMERIC(10,2) NOT NULL
);

CREATE TABLE orders (
    order_id       INT PRIMARY KEY,
    customer_id    INT NOT NULL REFERENCES customers,
    order_date     DATE NOT NULL,
    channel        TEXT NOT NULL,        -- Organic, Email, Paid Search, Paid Social
    promised_date  DATE NOT NULL,
    delivered_date DATE NOT NULL
);

-- Line revenue = quantity * unit_price * (1 - discount)
CREATE TABLE order_items (
    order_item_id INT PRIMARY KEY,
    order_id      INT NOT NULL REFERENCES orders,
    product_id    INT NOT NULL REFERENCES products,
    quantity      INT NOT NULL,
    unit_price    NUMERIC(10,2) NOT NULL,
    discount      NUMERIC(4,2) NOT NULL  -- 0.10 means 10% off
);

CREATE TABLE returns (
    return_id     INT PRIMARY KEY,
    order_item_id INT NOT NULL REFERENCES order_items,
    return_date   DATE NOT NULL,
    reason        TEXT NOT NULL
);

CREATE TABLE marketing_spend (
    spend_date DATE NOT NULL,
    channel    TEXT NOT NULL,
    amount     NUMERIC(10,2) NOT NULL,
    PRIMARY KEY (spend_date, channel)
);

CREATE TABLE stockouts (
    stockout_id INT PRIMARY KEY,
    product_id  INT NOT NULL REFERENCES products,
    start_date  DATE NOT NULL,
    end_date    DATE NOT NULL
);

CREATE TABLE support_tickets (
    ticket_id    INT PRIMARY KEY,
    customer_id  INT NOT NULL REFERENCES customers,
    created_date DATE NOT NULL,
    topic        TEXT NOT NULL           -- Late delivery, Out of stock, Billing, Product question
);

CREATE INDEX ON orders (order_date);
CREATE INDEX ON orders (customer_id);
CREATE INDEX ON order_items (order_id);
CREATE INDEX ON order_items (product_id);

-- Read-only login for the agents: even a bad LLM query cannot change data.
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'analyst_ro') THEN
        CREATE ROLE analyst_ro LOGIN PASSWORD 'readonly_local';
    END IF;
END $$;
GRANT USAGE ON SCHEMA public TO analyst_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO analyst_ro;
