import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from customer_analytics import add_rfm_scores, assign_segments
from data_prep import build_rfm, clean_data


def raw_rows() -> pd.DataFrame:
    return pd.DataFrame({
        "Invoice": ["INV1", "INV1", "C999", "INV2", "INV3", "INV4"],
        "StockCode": ["A", "A", "B", "B", "C", "D"],
        "Description": ["x"] * 6,
        "Quantity": [2, 1, -1, 0, 3, 1],
        "InvoiceDate": pd.date_range("2020-01-01", periods=6, freq="D"),
        "Price": [10.0, 10.0, 5.0, 5.0, -1.0, 2.0],
        "Customer ID": [1.0, 1.0, 2.0, None, 3.0, 4.0],
        "Country": ["UK"] * 6,
    })


def test_clean_data_removes_invalid_rows():
    out = clean_data(raw_rows())
    # INV3 has Quantity 0 and Price -1 -> removed; INV4 CustomerID missing -> removed;
    # C999 cancellation -> removed. Only INV1 (2 rows, one is a dup? no - distinct qty) remains + INV2 qty0 removed.
    assert "Revenue" in out.columns
    assert (out["Quantity"] > 0).all()
    assert (out["Price"] > 0).all()
    assert not out["InvoiceNo"].astype(str).str.startswith("C").any()
    assert out["CustomerID"].notna().all()
    assert len(out) == 3  # two INV1 lines + INV4 survive


def test_clean_data_revenue_equals_qty_times_price():
    out = clean_data(raw_rows())
    assert (out["Revenue"] == out["Quantity"] * out["Price"]).all()


def test_build_rfm_aggregates_per_customer():
    cleaned = clean_data(raw_rows())
    rfm = build_rfm(cleaned)
    assert list(rfm.columns) == ["CustomerID", "Recency", "Frequency", "Monetary"]
    assert len(rfm) == 2  # customers 1.0 and 4.0 survive cleaning
    row = rfm[rfm["CustomerID"] == 1.0].iloc[0]
    assert row["Frequency"] == 1
    assert row["Monetary"] == pytest.approx(30.0)


def test_rfm_scores_and_segments_ranges():
    rfm = pd.DataFrame({
        "CustomerID": range(20),
        "Recency": list(range(20)),
        "Frequency": [1, 2, 3, 1, 5] * 4,
        "Monetary": [10, 50, 100, 200, 500] * 4,
    })
    scored = add_rfm_scores(rfm)
    assert scored["R_Score"].between(1, 5).all()
    assert scored["F_Score"].between(1, 5).all()
    assert scored["M_Score"].between(1, 5).all()
    segmented = assign_segments(scored)
    assert segmented["Segment"].isin(["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Lost", "Others"]).all()
