"""Business-insights analysis for NeuralRetail.

Produces Pareto analysis, revenue breakdowns, return/cancellation rates,
basket (market-basket) analysis, and reports/key_findings.md.
"""

from pathlib import Path
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

BASE_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = BASE_DIR / "reports"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def load_cleaned() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "cleaned_data.csv", parse_dates=["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype("int64")
    df["Month"] = df["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    return df


def pareto(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Revenue concentration for customers and products."""
    cust = df.groupby("CustomerID")["Revenue"].sum().sort_values(ascending=False)
    cust = cust.reset_index()
    cust["cum_share"] = cust["Revenue"].cumsum() / cust["Revenue"].sum() * 100
    cust["cum_count_share"] = np.arange(1, len(cust) + 1) / len(cust) * 100
    top20_mask = cust["cum_count_share"] <= 20
    cust_summary = {
        "customers_total": len(cust),
        "top20pct_count": int(top20_mask.sum()),
        "top20pct_revenue_share": float(cust.loc[top20_mask, "Revenue"].sum() / cust["Revenue"].sum() * 100),
        "customers_for_80pct": int((cust["cum_share"] <= 80).sum() + 1),
    }

    prod = df.groupby("StockCode")["Revenue"].sum().sort_values(ascending=False).reset_index()
    prod["cum_share"] = prod["Revenue"].cumsum() / prod["Revenue"].sum() * 100
    prod["cum_count_share"] = np.arange(1, len(prod) + 1) / len(prod) * 100
    prod_summary = {
        "products_total": len(prod),
        "top20pct_count": int((prod["cum_count_share"] <= 20).sum()),
        "top20pct_revenue_share": float(prod.loc[prod["cum_count_share"] <= 20, "Revenue"].sum() / prod["Revenue"].sum() * 100),
        "products_for_80pct": int((prod["cum_share"] <= 80).sum() + 1),
    }
    return pd.DataFrame([cust_summary]), pd.DataFrame([prod_summary])


def revenue_breakdowns(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    out["by_country"] = df.groupby("Country", as_index=False)["Revenue"].sum().sort_values("Revenue", ascending=False)
    out["by_category"] = df.groupby("Category", as_index=False)["Revenue"].sum().sort_values("Revenue", ascending=False)
    out["by_customer_type"] = df.groupby("CustomerType", as_index=False)["Revenue"].sum().sort_values("Revenue", ascending=False)
    out["by_payment"] = df.groupby("PaymentMethod", as_index=False)["Revenue"].sum().sort_values("Revenue", ascending=False)
    monthly = df.groupby("Month", as_index=False).agg(revenue=("Revenue", "sum"), orders=("InvoiceNo", "nunique"), customers=("CustomerID", "nunique"))
    monthly["mom_growth_pct"] = monthly["revenue"].pct_change() * 100
    out["monthly"] = monthly.sort_values("Month")
    return out


def return_rates(df: pd.DataFrame, raw_path: Path) -> pd.DataFrame:
    """Cancellation/return rate per category and country using the raw workbook."""
    if not raw_path.exists():
        return pd.DataFrame()
    from data_prep import load_data
    raw = load_data(str(raw_path))
    raw["is_cancel"] = raw["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    raw["is_return"] = raw["Quantity"] < 0
    # Map categories from cleaned data via (InvoiceNo, StockCode, InvoiceDate) is heavy;
    # use cleaned data for denominators and raw for cancellation numerator by invoice.
    cancels = raw[raw["is_cancel"]].groupby("Country")["InvoiceNo"].nunique()
    total_inv = raw.groupby("Country")["InvoiceNo"].nunique()
    rate = (cancels / total_inv * 100).rename("cancel_rate_pct").reset_index()
    rate["cancelled_invoices"] = rate["Country"].map(cancels).fillna(0).astype(int)
    rate["total_invoices"] = rate["Country"].map(total_inv)
    return rate.sort_values("cancel_rate_pct", ascending=False)


def basket_analysis(df: pd.DataFrame, min_support: int = 20, top_n: int = 15) -> pd.DataFrame:
    """Simple co-occurrence pairs within invoices (support + lift proxy)."""
    # Use top products only to keep the pair space tractable.
    top_codes = df["StockCode"].value_counts().head(200).index
    sub = df[df["StockCode"].isin(top_codes)]
    baskets = sub.groupby("InvoiceNo")["StockCode"].apply(lambda s: sorted(set(s))).reset_index()
    baskets = baskets[baskets["StockCode"].apply(len) >= 2]
    counts = {}
    for items in baskets["StockCode"]:
        for a, b in combinations(items, 2):
            counts[(a, b)] = counts.get((a, b), 0) + 1
    n_baskets = len(baskets)
    desc_map = df.dropna(subset=["Description"]).groupby("StockCode")["Description"].first().to_dict()
    rows = []
    for (a, b), c in counts.items():
        if c < min_support:
            continue
        rows.append({"product_a": desc_map.get(a, a), "product_b": desc_map.get(b, b), "stock_a": a, "stock_b": b,
                     "co_occurrences": c, "support_pct": c / n_baskets * 100})
    out = pd.DataFrame(rows).sort_values("co_occurrences", ascending=False).head(top_n)
    return out


def seasonality(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["month"] = d["InvoiceDate"].dt.month
    return d.groupby("month", as_index=False)["Revenue"].sum().sort_values("month")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_cleaned()

    cust_pareto, prod_pareto = pareto(df)
    cust_pareto.to_csv(REPORTS_DIR / "pareto_customers.csv", index=False)
    prod_pareto.to_csv(REPORTS_DIR / "pareto_products.csv", index=False)

    breakdowns = revenue_breakdowns(df)
    for name, frame in breakdowns.items():
        frame.to_csv(REPORTS_DIR / f"revenue_{name}.csv", index=False)

    rates = return_rates(df, BASE_DIR / "data" / "raw" / "online_retail_II.xlsx")
    if not rates.empty:
        rates.to_csv(REPORTS_DIR / "return_rate_by_country.csv", index=False)

    baskets = basket_analysis(df)
    baskets.to_csv(REPORTS_DIR / "basket_analysis.csv", index=False)

    seas = seasonality(df)
    seas.to_csv(REPORTS_DIR / "seasonality_monthly.csv", index=False)

    # ---- key findings ----
    monthly = breakdowns["monthly"]
    peak = monthly.loc[monthly["revenue"].idxmax()]
    q4 = monthly[monthly["Month"].dt.month.isin([11, 12])]
    rest = monthly[~monthly["Month"].dt.month.isin([11, 12])]
    findings = [
        f"**Revenue concentration:** the top 20% of customers generate {cust_pareto.iloc[0]['top20pct_revenue_share']:.1f}% of revenue; just {cust_pareto.iloc[0]['customers_for_80pct']:,} customers account for 80% of sales.",
        f"**Product concentration:** the top 20% of products generate {prod_pareto.iloc[0]['top20pct_revenue_share']:.1f}% of revenue.",
        f"**Peak season:** {peak['Month']:%B %Y} is the best month (£{peak['revenue']:,.0f}); Nov–Dec average £{q4['revenue'].mean():,.0f}/month vs £{rest['revenue'].mean():,.0f}/month for the rest of the year.",
        f"**Customer base:** {df['CustomerID'].nunique():,} customers across {df['Country'].nunique()} countries; the UK dominates with {breakdowns['by_country'].iloc[0]['Revenue'] / df['Revenue'].sum() * 100:.1f}% of revenue.",
        f"**Payment mix:** {breakdowns['by_payment'].iloc[0]['PaymentMethod']} is the most-used channel ({breakdowns['by_payment'].iloc[0]['Revenue'] / df['Revenue'].sum() * 100:.1f}% of revenue).",
        f"**Category mix:** {breakdowns['by_category'].iloc[0]['Category']} leads category revenue at £{breakdowns['by_category'].iloc[0]['Revenue']:,.0f}.",
        f"**Order size:** average order value is £{df.groupby('InvoiceNo')['Revenue'].sum().mean():.2f} across {df['InvoiceNo'].nunique():,} orders.",
        f"**Growth:** month-over-month revenue growth ranges from {monthly['mom_growth_pct'].min():.1f}% to {monthly['mom_growth_pct'].max():.1f}%.",
    ]
    if not rates.empty:
        worst = rates.iloc[0]
        findings.append(f"**Returns:** {worst['Country']} has the highest cancellation rate at {worst['cancel_rate_pct']:.2f}% of invoices ({worst['cancelled_invoices']:,} cancelled).")

    recommendations = [
        "Protect the top 20% of customers with a loyalty/VIP programme — they carry most of the revenue.",
        "Build inventory and marketing plans around the Nov–Dec peak; pre-build stock 6–8 weeks ahead.",
        "Focus assortment effort on the top 20% of SKUs; long-tail products drive complexity, not revenue.",
        "Investigate the highest-cancellation country/segment for fulfilment or data-quality issues.",
        "Use basket-analysis pairs for cross-sell bundles and product placement.",
    ]

    lines = ["# NeuralRetail — Key Business Findings", ""]
    lines += [f"{i+1}. {f}" for i, f in enumerate(findings)]
    lines += ["", "## Recommendations", ""]
    lines += [f"{i+1}. {r}" for i, r in enumerate(recommendations)]
    lines += ["", f"> All figures computed from `data/processed/cleaned_data.csv` ({len(df):,} transactions). Synthetic columns are flagged in `docs/data_dictionary.md`."]
    (REPORTS_DIR / "key_findings.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(findings))
    print("\nWrote reports: pareto_*, revenue_*, return_rate_*, basket_analysis.csv, seasonality_monthly.csv, key_findings.md")


if __name__ == "__main__":
    main()
