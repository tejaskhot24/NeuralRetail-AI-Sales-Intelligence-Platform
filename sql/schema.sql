-- NeuralRetail schema (PostgreSQL)
-- Load with: psql $DATABASE_URL -f sql/schema.sql
-- Then load data: see sql/README.md

CREATE TABLE IF NOT EXISTS transactions (
    invoice_no      TEXT NOT NULL,
    stock_code      TEXT NOT NULL,
    description     TEXT,
    quantity        INTEGER NOT NULL,
    invoice_date    TIMESTAMP NOT NULL,
    price           NUMERIC(10,2) NOT NULL,
    customer_id     BIGINT,
    country         TEXT,
    category        TEXT,
    stock_level     INTEGER,
    customer_type   TEXT,
    payment_method  TEXT,
    revenue         NUMERIC(12,2) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_txn_date ON transactions (invoice_date);
CREATE INDEX IF NOT EXISTS idx_txn_customer ON transactions (customer_id);
CREATE INDEX IF NOT EXISTS idx_txn_category ON transactions (category);
CREATE INDEX IF NOT EXISTS idx_txn_country ON transactions (country);

CREATE TABLE IF NOT EXISTS customer_rfm (
    customer_id BIGINT PRIMARY KEY,
    recency     INTEGER NOT NULL,
    frequency   INTEGER NOT NULL,
    monetary    NUMERIC(12,2) NOT NULL
);

CREATE TABLE IF NOT EXISTS forecast_weekly (
    period      DATE NOT NULL,
    series      TEXT NOT NULL,
    yhat        NUMERIC(12,2),
    yhat_lower  NUMERIC(12,2),
    yhat_upper  NUMERIC(12,2),
    PRIMARY KEY (period, series)
);

CREATE TABLE IF NOT EXISTS inventory_risk (
    category              TEXT PRIMARY KEY,
    stock_units           NUMERIC,
    avg_price             NUMERIC,
    avg_weekly_units      NUMERIC,
    forecast_weekly_revenue NUMERIC,
    forecast_weekly_units NUMERIC,
    weeks_of_cover        NUMERIC,
    stockout_risk         TEXT,
    overstock_risk        BOOLEAN,
    uncovered_weeks       NUMERIC,
    revenue_at_risk       NUMERIC
);
