from functools import lru_cache
from pathlib import Path
import pickle

import pandas as pd

try:
    from .data_prep import build_rfm, clean_data, load_data
except ImportError:  # pragma: no cover - keeps direct script execution working
    from data_prep import build_rfm, clean_data, load_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def processed_path(filename: str) -> Path:
    return PROCESSED_DIR / filename


def model_path(filename: str) -> Path:
    return MODELS_DIR / filename


def load_processed_csv(filename: str) -> pd.DataFrame:
    path = processed_path(filename)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def load_cleaned_data() -> pd.DataFrame:
    # Try to load full dataset first, fall back to sample
    try:
        cleaned_df = load_processed_csv("cleaned_data.csv")
    except FileNotFoundError:
        try:
            cleaned_df = load_processed_csv("cleaned_data_sample.csv")
        except FileNotFoundError:
            raise FileNotFoundError("Neither cleaned_data.csv nor cleaned_data_sample.csv found in data/processed/")
    cleaned_df["InvoiceDate"] = pd.to_datetime(cleaned_df["InvoiceDate"])
    return cleaned_df


def load_customer_segments() -> pd.DataFrame:
    return load_processed_csv("customer_segments.csv")


def load_inventory_status() -> pd.DataFrame:
    return load_processed_csv("inventory_status.csv")


def load_customer_rfm() -> pd.DataFrame:
    return load_processed_csv("customer_rfm.csv")


@lru_cache(maxsize=1)
def load_pickle_model(filename: str):
    path = model_path(filename)
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("rb") as model_file:
        return pickle.load(model_file)


def load_prophet_model():
    return load_pickle_model("prophet_model.pkl")


def load_churn_model():
    return load_pickle_model("churn_model.pkl")


def build_customer_rfm() -> pd.DataFrame:
    try:
        return load_customer_rfm()
    except FileNotFoundError:
        raw_df = load_data("data/raw/online_retail_II.xlsx")
        return build_rfm(clean_data(raw_df))


def monthly_sales_frame(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    return (
        cleaned_df.assign(Month=cleaned_df["InvoiceDate"].dt.to_period("M").dt.to_timestamp())
        .groupby("Month", as_index=False)["Revenue"]
        .sum()
        .sort_values("Month")
    )


def top_products_frame(cleaned_df: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    return (
        cleaned_df.dropna(subset=["Description"])
        .groupby("Description", as_index=False)["Revenue"]
        .sum()
        .sort_values("Revenue", ascending=False)
        .head(limit)
    )


def bottom_products_frame(cleaned_df: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    return (
        cleaned_df.dropna(subset=["Description"])
        .groupby("Description", as_index=False)["Revenue"]
        .sum()
        .sort_values("Revenue", ascending=True)
        .head(limit)
    )


def daily_demand_frame(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    return (
        cleaned_df.assign(ds=cleaned_df["InvoiceDate"].dt.normalize())
        .groupby("ds", as_index=False)["Revenue"]
        .sum()
        .rename(columns={"Revenue": "y"})
        .sort_values("ds")
    )


def top_product(cleaned_df: pd.DataFrame) -> str:
    top_products = top_products_frame(cleaned_df, limit=1)
    return top_products.iloc[0]["Description"] if not top_products.empty else "N/A"


def churn_rate_from_cleaned(cleaned_df: pd.DataFrame, recency_threshold_days: int = 90) -> float:
    reference_date = cleaned_df["InvoiceDate"].max() + pd.Timedelta(days=1)
    customer_last_purchase = cleaned_df.groupby("CustomerID")["InvoiceDate"].max()
    recency_days = (reference_date - customer_last_purchase).dt.days
    return float((recency_days > recency_threshold_days).mean() * 100)


def dashboard_summary() -> dict[str, float | int | str]:
    cleaned_df = load_cleaned_data()
    inventory_df = load_inventory_status()
    return {
        "total_revenue": float(cleaned_df["Revenue"].sum()),
        "total_customers": int(cleaned_df["CustomerID"].nunique()),
        "churn_rate": churn_rate_from_cleaned(cleaned_df),
        "top_product": top_product(cleaned_df),
        "low_stock_items": int((inventory_df["StockStatus"] == "Low Stock").sum()),
    }


load_processed_csv = lru_cache(maxsize=8)(load_processed_csv)
load_cleaned_data = lru_cache(maxsize=1)(load_cleaned_data)
load_customer_segments = lru_cache(maxsize=1)(load_customer_segments)
load_inventory_status = lru_cache(maxsize=1)(load_inventory_status)
load_customer_rfm = lru_cache(maxsize=1)(load_customer_rfm)
build_customer_rfm = lru_cache(maxsize=1)(build_customer_rfm)
dashboard_summary = lru_cache(maxsize=1)(dashboard_summary)
