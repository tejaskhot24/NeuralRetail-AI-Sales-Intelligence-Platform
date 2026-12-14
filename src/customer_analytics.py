"""Customer analytics for NeuralRetail.

Builds RFM quintile scores, named segments, K-Means validation (elbow +
silhouette), segment profiles, historical CLV, and monthly cohort retention.
Outputs CSVs and charts under reports/.
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_prep import build_rfm

BASE_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = BASE_DIR / "reports"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def load_cleaned() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "cleaned_data.csv", parse_dates=["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype("int64")
    return df


def rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    return build_rfm(df)


def add_rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    """Quintile scores 1-5; Recency reversed (lower recency = better)."""
    out = rfm.copy()
    out["R_Score"] = pd.qcut(out["Recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    out["F_Score"] = pd.qcut(out["Frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["M_Score"] = pd.qcut(out["Monetary"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["RFM_Score"] = out["R_Score"].astype(str) + out["F_Score"].astype(str) + out["M_Score"].astype(str)
    return out


def assign_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Named lifecycle segments from RFM scores (industry-standard rules)."""
    out = rfm.copy()
    r, f, m = out["R_Score"], out["F_Score"], out["M_Score"]
    conditions = [
        (r >= 4) & (f >= 4) & (m >= 4),
        (r >= 3) & (f >= 3),
        (r >= 4) & (f <= 2),
        (r <= 2) & (f >= 3),
        (r <= 2) & (f <= 2),
    ]
    choices = ["Champions", "Loyal Customers", "Potential Loyalists", "At Risk", "Lost"]
    out["Segment"] = np.select(conditions, choices, default="Others")
    return out


SEGMENT_ACTIONS = {
    "Champions": "Reward with VIP perks and early access to new products.",
    "Loyal Customers": "Upsell premium tiers and referral incentives.",
    "Potential Loyalists": "Send targeted promotions to increase purchase frequency.",
    "At Risk": "Win-back campaigns with discounts; investigate churn drivers.",
    "Lost": "Reactivation email series; low-cost win-back offers only.",
    "Others": "Nurture with content and occasional offers to move them up the ladder.",
}


def kmeans_validation(rfm: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Elbow + silhouette over k=2..10 on scaled RFM."""
    X = StandardScaler().fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
    inertias, sils = [], []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X, km.labels_))
    elbow = pd.DataFrame({"k": range(2, 11), "inertia": inertias, "silhouette": sils})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(elbow["k"], elbow["inertia"], "o-")
    axes[0].set_title("Elbow (inertia)")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia")
    axes[1].plot(elbow["k"], elbow["silhouette"], "o-", color="darkorange")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette")
    fig.tight_layout()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS_DIR / "kmeans_elbow_silhouette.png", dpi=150)
    plt.close(fig)
    return elbow, elbow


def segment_profiles(df: pd.DataFrame, rfm_scored: pd.DataFrame) -> pd.DataFrame:
    """Size, revenue share, AOV, frequency, recency per segment."""
    merged = df.merge(rfm_scored[["CustomerID", "Segment", "Recency", "Frequency", "Monetary"]], on="CustomerID")
    orders = merged.groupby("CustomerID")["InvoiceNo"].nunique().rename("Orders")
    prof = merged.groupby("Segment").agg(
        customers=("CustomerID", "nunique"),
        revenue=("Revenue", "sum"),
        orders=("InvoiceNo", "nunique"),
        avg_recency=("Recency", "mean"),
        avg_frequency=("Frequency", "mean"),
        avg_monetary=("Monetary", "mean"),
    ).reset_index()
    total_rev = prof["revenue"].sum()
    total_cust = prof["customers"].sum()
    prof["revenue_share_pct"] = prof["revenue"] / total_rev * 100
    prof["customer_share_pct"] = prof["customers"] / total_cust * 100
    prof["avg_order_value"] = prof["revenue"] / prof["orders"].replace(0, np.nan)
    prof["recommended_action"] = prof["Segment"].map(SEGMENT_ACTIONS)
    return prof.sort_values("revenue", ascending=False)


def historical_clv(df: pd.DataFrame, rfm_scored: pd.DataFrame) -> pd.DataFrame:
    """Simple historical CLV = average revenue per order × orders per year × expected lifetime.

    Expected lifetime uses a simple retention heuristic: 1/(1 - repeat_rate)
    capped at 5 years.
    """
    cust = df.groupby("CustomerID").agg(
        orders=("InvoiceNo", "nunique"), revenue=("Revenue", "sum"),
        first=("InvoiceDate", "min"), last=("InvoiceDate", "max"),
    ).reset_index()
    span_days = (cust["last"] - cust["first"]).dt.days.clip(lower=1)
    cust["orders_per_year"] = cust["orders"] / (span_days / 365.25)
    cust["aov"] = cust["revenue"] / cust["orders"].replace(0, np.nan)
    repeat_rate = (cust["orders"] > 1).mean()
    expected_years = min(1 / max(1 - repeat_rate, 0.05), 5.0)
    cust["clv"] = cust["aov"] * cust["orders_per_year"] * expected_years
    out = cust.merge(rfm_scored[["CustomerID", "Segment"]], on="CustomerID")
    return out


def cohort_retention(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly cohort retention heatmap table."""
    d = df.copy()
    d["order_month"] = d["InvoiceDate"].dt.to_period("M")
    first_purchase = d.groupby("CustomerID")["order_month"].min().rename("cohort")
    d = d.merge(first_purchase, on="CustomerID")
    d["period_index"] = (d["order_month"].dt.year - d["cohort"].dt.year) * 12 + (d["order_month"].dt.month - d["cohort"].dt.month)
    cohort_size = d.groupby("cohort")["CustomerID"].nunique().rename("cohort_size")
    retention = d.groupby(["cohort", "period_index"])["CustomerID"].nunique().unstack(fill_value=0)
    retention = retention.div(cohort_size, axis=0) * 100
    retention.index = retention.index.astype(str)
    retention.to_csv(REPORTS_DIR / "cohort_retention.csv")

    fig, ax = plt.subplots(figsize=(12, 7))
    data = retention.iloc[:18, :12]
    im = ax.imshow(data.values, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(data.shape[1]), [f"M{m}" for m in data.columns])
    ax.set_yticks(range(len(data.index)), data.index)
    ax.set_title("Monthly cohort retention (%)")
    ax.set_xlabel("Months since first purchase")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 50 else "black")
    fig.colorbar(im, ax=ax, label="% of cohort active")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "cohort_retention.png", dpi=150)
    plt.close(fig)
    return retention


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_cleaned()
    rfm = rfm_table(df)
    rfm_scored = assign_segments(add_rfm_scores(rfm))
    rfm_scored.to_csv(PROCESSED_DIR / "customer_rfm_scored.csv", index=False)

    elbow, _ = kmeans_validation(rfm)
    elbow.to_csv(REPORTS_DIR / "kmeans_elbow_silhouette.csv", index=False)

    profiles = segment_profiles(df, rfm_scored)
    profiles.to_csv(REPORTS_DIR / "segment_profiles.csv", index=False)

    clv = historical_clv(df, rfm_scored)
    clv.to_csv(PROCESSED_DIR / "customer_clv.csv", index=False)

    retention = cohort_retention(df)

    # KMeans vs RFM segment comparison: crosstab of existing kmeans labels vs RFM segments
    seg_path = PROCESSED_DIR / "customer_segments.csv"
    if seg_path.exists():
        km = pd.read_csv(seg_path)
        cmp = rfm_scored[["CustomerID", "Segment"]].merge(km[["CustomerID", "Segment"]].rename(columns={"Segment": "KMeans_Segment"}), on="CustomerID", how="inner")
        crosstab = pd.crosstab(cmp["KMeans_Segment"], cmp["Segment"])
        crosstab.to_csv(REPORTS_DIR / "kmeans_vs_rfm_segments.csv")

    print("Segment profiles:")
    print(profiles[["Segment", "customers", "revenue", "revenue_share_pct", "avg_order_value"]].to_string(index=False))
    print(f"\nCohort matrix: {retention.shape[0]} cohorts x {retention.shape[1]} periods")
    print("Artifacts written to reports/ and data/processed/")


if __name__ == "__main__":
    main()
