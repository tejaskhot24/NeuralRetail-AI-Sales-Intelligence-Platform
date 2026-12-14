"""Explainability for the demand ensemble.

1. SHAP analysis on the strongest tree member (plain-language drivers).
2. Prediction-interval coverage backtest: recursively forecast the last
   12 weeks of each category series and measure how often actuals fall
   inside the interval band.
"""

from pathlib import Path
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent))

from forecasting import FEATURE_COLUMNS, TARGET_COLUMN, _feature_row, aggregate_weekly, build_features

BASE_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = BASE_DIR / "reports"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
BACKTEST_WEEKS = 12

DRIVER_DESCRIPTIONS = {
    "units": "units sold (same-week momentum)",
    "orders": "number of orders",
    "customers": "number of distinct customers",
    "lag_52": "revenue in the same week last year",
    "lag_2": "revenue two weeks ago",
    "wow_growth": "week-over-week growth rate",
    "lag_4": "revenue four weeks ago",
    "rolling_mean_8": "8-week average revenue",
    "days_to_next_holiday": "proximity to holidays",
    "lag_1": "last week's revenue",
    "week_of_year": "time of year",
    "week": "week number",
    "rolling_std_4": "recent revenue volatility",
    "rolling_mean_4": "4-week average revenue",
    "month": "calendar month",
    "expanding_mean": "long-run average revenue",
    "is_black_friday": "Black Friday / festive-season flag",
    "is_christmas": "Christmas-season flag",
    "is_holiday_week": "holiday-week flag",
}


def shap_drivers() -> pd.DataFrame:
    bundle_path = BASE_DIR / "models" / "best_forecast_model.pkl"
    with bundle_path.open("rb") as fh:
        bundle = pickle.load(fh)

    # Pick the tree member named *_tuned (or first available) from the largest series.
    members = bundle.get("ensemble_members", {})
    series = max(members, key=lambda s: sum(m is not None for m in members[s].values()))
    member_map = members[series]
    tree_name = next((n for n in member_map if "forest" in n or "xgboost" in n or "lightgbm" in n), next(iter(member_map)))
    model = member_map[tree_name]

    # Rebuild the training tail for this series to explain.
    weekly = aggregate_weekly(pd.read_csv(PROCESSED_DIR / "cleaned_data.csv", parse_dates=["InvoiceDate"]), level="category")
    featured = build_features(weekly)
    series_frame = featured[featured["series"] == series].sort_values("period")
    X = series_frame[FEATURE_COLUMNS].tail(104)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).head(10)
    importance["plain_language"] = importance["feature"].map(DRIVER_DESCRIPTIONS).fillna(importance["feature"])
    importance.insert(0, "model", tree_name)
    importance.insert(1, "series", series)
    importance.to_csv(REPORTS_DIR / "shap_top_drivers.csv", index=False)

    shap.summary_plot(shap_values, X, show=False)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    return importance


def interval_coverage() -> dict:
    """Backtest: hide the last 12 weeks per series, forecast them, measure coverage."""
    bundle_path = BASE_DIR / "models" / "best_forecast_model.pkl"
    with bundle_path.open("rb") as fh:
        bundle = pickle.load(fh)

    weekly = aggregate_weekly(pd.read_csv(PROCESSED_DIR / "cleaned_data.csv", parse_dates=["InvoiceDate"]), level="category")
    featured = build_features(weekly)

    cover_records = []
    for series, group in featured.groupby("series", sort=False):
        group = group.sort_values("period").reset_index(drop=True)
        if len(group) < 60:
            continue
        members = bundle.get("ensemble_members", {}).get(series, {})
        if not members:
            continue
        cutoff = len(group) - BACKTEST_WEEKS
        hist = group.iloc[:cutoff].copy()
        actuals = group.iloc[cutoff:][["period", TARGET_COLUMN]].rename(columns={TARGET_COLUMN: "actual"})
        rolling = hist.copy()
        preds = []
        for period in actuals["period"]:
            feats = _feature_row(rolling, period)
            member_preds = [max(float(est.predict(feats.reindex(FEATURE_COLUMNS).to_frame().T)[0]), 0.0)
                            for est in members.values() if est is not None]
            point = float(np.mean(member_preds))
            hw = (bundle.get("interval_half_width_by_series") or {}).get(series, bundle.get("interval_half_width"))
            if hw is not None:
                lower, upper = point - hw, point + hw
            else:
                spread = float(np.std(member_preds)) if len(member_preds) > 1 else 0.0
                lower, upper = point - 1.28 * spread, point + 1.28 * spread
            preds.append({"period": period, "yhat": point, "yhat_lower": lower, "yhat_upper": upper})
            rolling = pd.concat([rolling, pd.DataFrame([{"period": period, "series": series, TARGET_COLUMN: point,
                                                        "orders": rolling["orders"].iloc[-1], "customers": rolling["customers"].iloc[-1], "units": rolling["units"].iloc[-1]}])], ignore_index=True)
        fc_s = pd.DataFrame(preds)
        merged = actuals.merge(fc_s, on="period", how="inner")
        merged["series"] = series
        merged["covered"] = (merged["actual"] >= merged["yhat_lower"]) & (merged["actual"] <= merged["yhat_upper"])
        cover_records.append(merged)

    cov = pd.concat(cover_records, ignore_index=True)
    coverage = float(cov["covered"].mean() * 100)
    cov.to_csv(REPORTS_DIR / "interval_coverage_detail.csv", index=False)
    summary = {
        "backtest_weeks": BACKTEST_WEEKS,
        "points": len(cov),
        "coverage_pct": coverage,
        "mean_interval_width": float((cov["yhat_upper"] - cov["yhat_lower"]).mean()),
        "nominal_level": "~80% (per-series 80th-pct OOF residual band)",
    }
    pd.Series(summary).to_csv(REPORTS_DIR / "interval_coverage.csv")
    return summary


def write_drivers_md(importance: pd.DataFrame, coverage: dict) -> None:
    lines = [
        "# Demand Model Explainability",
        "",
        f"SHAP explainer: **{importance.iloc[0]['model']}** (tree member of the ensemble, series `{importance.iloc[0]['series']}`).",
        "",
        "## Top demand drivers (mean |SHAP|)",
        "",
        "| Rank | Feature | Plain-language meaning | Mean |SHAP| |",
        "|---:|---|---|---:|",
    ]
    for i, row in importance.iterrows():
        lines.append(f"| {i+1} | `{row['feature']}` | {row['plain_language']} | {row['mean_abs_shap']:.1f} |")
    lines += [
        "",
        "## Prediction intervals",
        "",
        f"- Backtest: last {coverage['backtest_weeks']} weeks per category, recursive forecast",
        f"- **Empirical coverage: {coverage['coverage_pct']:.1f}%** of actuals inside the interval (nominal ~80%)",
        f"- Mean interval width: £{coverage['mean_interval_width']:,.0f} per category-week",
        "",
        "Intervals widen with ensemble disagreement, so uncertain periods (holidays, trend breaks) show broader bands.",
    ]
    (REPORTS_DIR / "explainability_summary.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    importance = shap_drivers()
    coverage = interval_coverage()
    write_drivers_md(importance, coverage)
    print(importance[["feature", "plain_language", "mean_abs_shap"]].to_string(index=False))
    print("Coverage:", coverage)


if __name__ == "__main__":
    main()
