"""Inventory risk analysis: forecast demand vs synthetic Stock_Level.

Forecasts are in revenue; Stock_Level is units per SKU. We convert forecast
revenue to estimated units using each category's average realised price, then
compare weekly unit demand against total category stock to flag stockout and
overstocks risk. Outputs reports/inventory_risk_by_category.csv and
reports/inventory_risk_summary.md.
"""

from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forecasting import build_features, aggregate_weekly, predict_future

BASE_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = BASE_DIR / "reports"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
HORIZON_WEEKS = 12
STOCKOUT_WEEKS = 4.0
OVERSTOCK_WEEKS = 26.0


def load_cleaned() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "cleaned_data.csv", parse_dates=["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype("int64")
    return df


def category_stock(df: pd.DataFrame) -> pd.DataFrame:
    """Total on-hand units per category = sum of per-SKU Stock_Level."""
    sku = df.groupby(["StockCode", "Category"], as_index=False)["Stock_Level"].first()
    return sku.groupby("Category", as_index=False)["Stock_Level"].sum().rename(columns={"Stock_Level": "stock_units"})


def category_avg_price(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("Category").agg(revenue=("Revenue", "sum"), units=("Quantity", "sum")).reset_index()
    g["avg_price"] = g["revenue"] / g["units"].replace(0, np.nan)
    return g[["Category", "avg_price"]]


def historical_weekly_units(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["period"] = d["InvoiceDate"].dt.to_period("W-SUN").dt.start_time
    return d.groupby(["period", "Category"], as_index=False)["Quantity"].sum().rename(columns={"Quantity": "units"})


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_cleaned()

    stock = category_stock(df)
    prices = category_avg_price(df)

    # Historical weekly units per category (for demand run-rate).
    units_weekly = historical_weekly_units(df)
    avg_weekly_units = units_weekly.groupby("Category")["units"].mean().rename("avg_weekly_units")

    # Forecast revenue per category for next HORIZON_WEEKS using the saved ensemble.
    bundle_path = BASE_DIR / "models" / "best_forecast_model.pkl"
    weekly = aggregate_weekly(df, level="category")
    featured = build_features(weekly)
    if bundle_path.exists():
        with bundle_path.open("rb") as fh:
            bundle = pickle.load(fh)
        fc = predict_future(bundle, featured, horizon_weeks=HORIZON_WEEKS)
        fc_avg_rev = fc.groupby("series")["yhat"].mean().rename("forecast_weekly_revenue")
        fc_avg_rev.index.name = "Category"
        fc_avg_rev = fc_avg_rev.reset_index()
    else:
        fc_avg_rev = (avg_weekly_units * prices.set_index("Category")["avg_price"]).rename("forecast_weekly_revenue").rename_axis("Category").reset_index()

    risk = stock.merge(prices, on="Category").merge(avg_weekly_units, on="Category").merge(fc_avg_rev, on="Category")
    risk["forecast_weekly_units"] = risk["forecast_weekly_revenue"] / risk["avg_price"].replace(0, np.nan)
    risk["weeks_of_cover"] = risk["stock_units"] / risk["forecast_weekly_units"].replace(0, np.nan)
    risk["stockout_risk"] = np.where(risk["weeks_of_cover"] < STOCKOUT_WEEKS, "High", np.where(risk["weeks_of_cover"] < 8, "Medium", "Low"))
    risk["overstock_risk"] = risk["weeks_of_cover"] > OVERSTOCK_WEEKS
    # Revenue at risk: forecast revenue for the weeks beyond cover, capped at horizon.
    risk["uncovered_weeks"] = (HORIZON_WEEKS - risk["weeks_of_cover"]).clip(lower=0, upper=HORIZON_WEEKS)
    risk["revenue_at_risk"] = risk["forecast_weekly_revenue"] * risk["uncovered_weeks"]

    risk = risk.sort_values("revenue_at_risk", ascending=False)
    risk.to_csv(REPORTS_DIR / "inventory_risk_by_category.csv", index=False)

    total_at_risk = float(risk["revenue_at_risk"].sum())
    total_fc_rev = float(risk["forecast_weekly_revenue"].sum() * HORIZON_WEEKS)
    lines = [
        "# Inventory Risk Summary",
        "",
        f"- Horizon: **{HORIZON_WEEKS} weeks** (ensemble forecast, revenue converted to units via category average price)",
        f"- Stockout threshold: **<{STOCKOUT_WEEKS:.0f} weeks of cover**; overstock threshold: **>{OVERSTOCK_WEEKS:.0f} weeks**",
        f"- Categories flagged stockout-risk: **{(risk['stockout_risk'] == 'High').sum()}** of {len(risk)}",
        f"- Categories flagged overstock: **{int(risk['overstock_risk'].sum())}**",
        f"- **Revenue at risk from stockouts: £{total_at_risk:,.0f}** over the next {HORIZON_WEEKS} weeks",
        f"- Forecast revenue over horizon (all categories): £{total_fc_rev:,.0f}",
        f"- Revenue at risk as share of forecast: **{total_at_risk / total_fc_rev * 100:.1f}%**" if total_fc_rev else "",
        "",
        "| Category | Stock units | Weekly units forecast | Weeks of cover | Risk | Revenue at risk (£) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for _, r in risk.iterrows():
        lines.append(f"| {r['Category']} | {r['stock_units']:,.0f} | {r['forecast_weekly_units']:,.0f} | {r['weeks_of_cover']:.1f} | {r['stockout_risk']} | {r['revenue_at_risk']:,.0f} |")
    lines += [
        "",
        "> `Stock_Level` is a synthetic per-SKU column (see `docs/data_dictionary.md`); treat absolute values as illustrative.",
    ]
    (REPORTS_DIR / "inventory_risk_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(risk[["Category", "stock_units", "forecast_weekly_units", "weeks_of_cover", "stockout_risk", "revenue_at_risk"]].to_string(index=False))
    print(f"\nTotal revenue at risk: £{total_at_risk:,.0f}")


if __name__ == "__main__":
    main()
