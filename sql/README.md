# NeuralRetail SQL Layer

PostgreSQL schema and analytical queries for the cleaned Online Retail II data.

## Setup

1. Create the database and apply the schema:

```bash
psql "$DATABASE_URL" -f sql/schema.sql
```

2. Load `data/processed/cleaned_data.csv` into `transactions`. Quick options:

```bash
# Option A: psql \copy (fast, no extra deps)
psql "$DATABASE_URL" -c "\\copy transactions(invoice_no,stock_code,description,quantity,invoice_date,price,customer_id,country,category,stock_level,customer_type,payment_method,revenue) FROM 'data/processed/cleaned_data.csv' CSV HEADER"

# Option B: pandas + SQLAlchemy (uses src/db.py engine)
python - <<'PY'
import pandas as pd
from src.db import engine
df = pd.read_csv('data/processed/cleaned_data.csv')
df.to_sql('transactions', engine, if_exists='append', index=False)
PY
```

3. Load derived tables:

```bash
python src/customer_analytics.py   # writes data/processed/customer_rfm_scored.csv
psql "$DATABASE_URL" -c "\\copy customer_rfm(customer_id,recency,frequency,monetary) FROM 'data/processed/customer_rfm_scored.csv' CSV HEADER"

python src/inventory_risk.py       # writes reports/inventory_risk_by_category.csv
psql "$DATABASE_URL" -c "\\copy inventory_risk(category,stock_units,avg_price,avg_weekly_units,forecast_weekly_revenue,forecast_weekly_units,weeks_of_cover,stockout_risk,overstock_risk,uncovered_weeks,revenue_at_risk) FROM 'reports/inventory_risk_by_category.csv' CSV HEADER"
```

## Queries (`queries.sql`)

| # | Business question | Technique |
|---|---|---|
| Q1 | How has revenue trended cumulatively? | `SUM() OVER` running total |
| Q2 | Who are the top customers? | `RANK()` window |
| Q3 | Which months grew month-over-month? | `LAG()` window |
| Q4 | Do cohorts retain over time? | cohort CTE + retention % |
| Q5 | RFM scores per customer | `NTILE(5)` quintiles |
| Q6 | Revenue concentration (Pareto) | `ROW_NUMBER` + cumulative share |
| Q7 | Cancellation rate by category | `FILTER` aggregate |
| Q8 | Which categories risk stockouts? | join `inventory_risk` |
| Q9 | Which markets matter most? | grouped revenue + share |
| Q10 | Day-of-week demand pattern | `EXTRACT(ISODOW)` |

> Q7 returns ~0 on the shipped cleaned table because cancellations are removed
> during cleaning — run it against the raw-loaded table for the true rate.
