import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from forecasting import FEATURE_COLUMNS, aggregate_weekly, build_features, sales_metrics


def sample_transactions() -> pd.DataFrame:
    dates = pd.date_range("2011-01-03", periods=80, freq="D")
    rows = []
    for i, day in enumerate(dates):
        for j in range(3):
            rows.append({
                "InvoiceNo": f"INV{i}{j}",
                "CustomerID": 1000 + j,
                "StockCode": f"SKU{j}",
                "Quantity": 1 + (i % 5),
                "Price": 2.0 + j,
                "InvoiceDate": day,
                "Revenue": (1 + (i % 5)) * (2.0 + j),
                "Category": ["A", "B", "C"][j],
            })
    return pd.DataFrame(rows)


def test_sales_metrics_perfect_prediction():
    metrics = sales_metrics([10.0, 20.0, 30.0], [10.0, 20.0, 30.0])
    assert metrics["mape"] == pytest.approx(0.0)
    assert metrics["wape"] == pytest.approx(0.0)
    assert metrics["rmse"] == pytest.approx(0.0)


def test_sales_metrics_known_values():
    metrics = sales_metrics([100.0, 200.0], [110.0, 180.0])
    assert metrics["mape"] == pytest.approx((10 / 100 + 20 / 200) / 2 * 100)
    assert metrics["wape"] == pytest.approx((10 + 20) / 300 * 100)
    assert metrics["rmse"] == pytest.approx(np.sqrt((100 + 400) / 2))


def test_sales_metrics_handles_zero_actuals():
    metrics = sales_metrics([0.0, 100.0], [5.0, 110.0])
    assert np.isfinite(metrics["mape"])
    assert np.isfinite(metrics["wape"])
    assert np.isfinite(metrics["smape"])


def test_aggregate_weekly_groups_by_category():
    weekly = aggregate_weekly(sample_transactions(), level="category")
    assert {"period", "series", "y", "orders", "customers", "units"} <= set(weekly.columns)
    assert weekly["series"].nunique() == 3
    assert weekly["y"].sum() == pytest.approx(sample_transactions()["Revenue"].sum())


def test_build_features_no_target_leakage():
    weekly = aggregate_weekly(sample_transactions(), level="category")
    featured = build_features(weekly)
    # Every feature column must exist and contain no NaN after filling.
    for col in FEATURE_COLUMNS:
        assert col in featured.columns
        assert featured[col].notna().all(), col
    # Lag features must equal prior target values within each series.
    one = featured[featured["series"] == "A"].sort_values("period").reset_index(drop=True)
    assert one.loc[1, "lag_1"] == pytest.approx(one.loc[0, "y"])
    assert one.loc[2, "lag_2"] == pytest.approx(one.loc[0, "y"])


def test_build_features_calendar_columns():
    weekly = aggregate_weekly(sample_transactions(), level="category")
    featured = build_features(weekly)
    for col in ["week", "month", "week_of_year", "is_holiday_week", "is_christmas", "is_black_friday", "days_to_next_holiday"]:
        assert col in featured.columns
    assert featured["days_to_next_holiday"].between(0, 365).all()
