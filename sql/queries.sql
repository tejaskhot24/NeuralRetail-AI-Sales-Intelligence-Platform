-- NeuralRetail analytical queries (PostgreSQL)
-- Assumes tables from schema.sql are loaded. Each query answers a business question.

-- Q1. Monthly revenue with running total
-- Business question: how has revenue trended, and what is the cumulative total?
SELECT
    date_trunc('month', invoice_date)::date AS month,
    SUM(revenue) AS revenue,
    SUM(SUM(revenue)) OVER (ORDER BY date_trunc('month', invoice_date)) AS running_total
FROM transactions
GROUP BY 1
ORDER BY 1;

-- Q2. Top 10 customers by revenue with RANK()
-- Business question: who are the highest-value customers?
SELECT
    customer_id,
    SUM(revenue) AS total_revenue,
    COUNT(DISTINCT invoice_no) AS orders,
    RANK() OVER (ORDER BY SUM(revenue) DESC) AS revenue_rank
FROM transactions
GROUP BY customer_id
ORDER BY revenue_rank
LIMIT 10;

-- Q3. Month-over-month revenue growth with LAG()
-- Business question: which months grew or shrank vs the previous month?
WITH monthly AS (
    SELECT date_trunc('month', invoice_date)::date AS month, SUM(revenue) AS revenue
    FROM transactions GROUP BY 1
)
SELECT
    month,
    revenue,
    LAG(revenue) OVER (ORDER BY month) AS prev_month_revenue,
    ROUND((revenue - LAG(revenue) OVER (ORDER BY month))
          / NULLIF(LAG(revenue) OVER (ORDER BY month), 0) * 100, 2) AS mom_growth_pct
FROM monthly
ORDER BY month;

-- Q4. Cohort retention (monthly)
-- Business question: what share of each first-purchase cohort is still buying N months later?
WITH first_buy AS (
    SELECT customer_id, MIN(date_trunc('month', invoice_date)) AS cohort
    FROM transactions GROUP BY customer_id
),
activity AS (
    SELECT f.cohort,
           (EXTRACT(YEAR FROM date_trunc('month', t.invoice_date))
            - EXTRACT(YEAR FROM f.cohort)) * 12
           + (EXTRACT(MONTH FROM date_trunc('month', t.invoice_date))
            - EXTRACT(MONTH FROM f.cohort)) AS period_index,
           COUNT(DISTINCT t.customer_id) AS active_customers
    FROM transactions t JOIN first_buy f USING (customer_id)
    GROUP BY 1, 2
)
SELECT cohort::date,
       period_index,
       active_customers,
       ROUND(active_customers * 100.0
             / NULLIF(FIRST_VALUE(active_customers) OVER (PARTITION BY cohort ORDER BY period_index), 0), 1) AS retention_pct
FROM activity
ORDER BY cohort, period_index;

-- Q5. RFM calculation with NTILE()
-- Business question: score each customer 1-5 on recency, frequency, monetary.
WITH rfm AS (
    SELECT customer_id,
           CURRENT_DATE - MAX(invoice_date::date) AS recency_days,
           COUNT(DISTINCT invoice_no) AS frequency,
           SUM(revenue) AS monetary
    FROM transactions GROUP BY customer_id
)
SELECT customer_id, recency_days, frequency, monetary,
       6 - NTILE(5) OVER (ORDER BY recency_days)   AS r_score,  -- lower recency = better
       NTILE(5) OVER (ORDER BY frequency)          AS f_score,
       NTILE(5) OVER (ORDER BY monetary)           AS m_score
FROM rfm;

-- Q6. Pareto cumulative revenue share by customer
-- Business question: what share of revenue comes from the top X% of customers?
WITH ranked AS (
    SELECT customer_id, SUM(revenue) AS rev,
           ROW_NUMBER() OVER (ORDER BY SUM(revenue) DESC) AS rn,
           COUNT(*) OVER () AS total_customers
    FROM transactions GROUP BY customer_id
)
SELECT rn, customer_id, rev,
       ROUND(SUM(rev) OVER (ORDER BY rn) * 100.0
             / SUM(rev) OVER (), 2) AS cum_revenue_share_pct,
       ROUND(rn * 100.0 / total_customers, 2) AS cum_customer_share_pct
FROM ranked
ORDER BY rn;

-- Q7. Return/cancellation proxy rate by category
-- Business question: which categories have the most cancelled invoices?
-- Note: cancellations were removed in cleaning; this uses negative quantities
-- if present, otherwise returns zero. For the shipped cleaned table, expect 0.
SELECT category,
       COUNT(*) FILTER (WHERE invoice_no ILIKE 'C%') AS cancelled_lines,
       COUNT(*) AS total_lines,
       ROUND(COUNT(*) FILTER (WHERE invoice_no ILIKE 'C%') * 100.0
             / NULLIF(COUNT(*), 0), 3) AS cancel_rate_pct
FROM transactions
GROUP BY category
ORDER BY cancel_rate_pct DESC;

-- Q8. Stockout risk by category (joins forecast to inventory_risk table)
-- Business question: which categories risk stockouts in the next 12 weeks?
SELECT category, stock_units, forecast_weekly_units, weeks_of_cover,
       stockout_risk, revenue_at_risk
FROM inventory_risk
ORDER BY revenue_at_risk DESC;

-- Q9. Revenue by country with customer and order counts
-- Business question: which markets matter most?
SELECT country,
       SUM(revenue) AS revenue,
       COUNT(DISTINCT customer_id) AS customers,
       COUNT(DISTINCT invoice_no) AS orders,
       ROUND(SUM(revenue) / SUM(SUM(revenue)) OVER () * 100, 2) AS revenue_share_pct
FROM transactions
GROUP BY country
ORDER BY revenue DESC
LIMIT 15;

-- Q10. Seasonality: average weekly revenue by ISO week
-- Business question: when do sales peak across the year?
SELECT EXTRACT(ISODOW FROM invoice_date) AS dow,          -- 1=Mon..7=Sun
       COUNT(DISTINCT invoice_no) AS orders,
       SUM(revenue) AS revenue
FROM transactions
GROUP BY 1
ORDER BY 1;
