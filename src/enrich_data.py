"""Regenerate the synthetic enrichment columns for Online Retail II.

The original enriched workbook is not in the repository, so this script
rebuilds `Category`, `Stock_Level`, `CustomerType`, and `PaymentMethod`
deterministically (seed=42) from the official UCI raw file, then cleans the
enriched frame so `cleaned_data.csv` matches the documented 803k-row table.

Category is derived from Description keywords (see docs/data_dictionary.md).
Stock_Level is constant per StockCode. CustomerType and PaymentMethod are
random assignments for demonstration only.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_prep import clean_data, load_data, save_processed

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "data" / "raw" / "online_retail_II.xlsx"
ENRICHED_PATH = BASE_DIR / "data" / "processed" / "enriched_raw.pkl"
SEED = 42

# Ordered keyword rules: first matching category wins (most specific first).
CATEGORY_RULES = [
    ("Seasonal", ["CHRISTMAS", "XMAS", "EASTER", "HALLOWEEN", "SANTA", "X'RES"]),
    ("Gift Items", ["GREETING", "GIFT", "WRAP", "BIRTHDAY", "CARD"]),
    ("Toys", ["TOY", "DOLL", "GAME", "PUZZLE", "TEDDY", "FELTCRAFT"]),
    ("Stationery", ["PENCIL", "PEN ", "NOTEBOOK", "STICKER", "RIBBON", "PAPER", "SIGN", "NAPKIN", "TUBE"]),
    ("Kitchen", ["KITCHEN", "MUG", "CUP", "BOWL", "PLATE", "GLASS", "TEA", "COFFEE", "PAN ", "OVEN", "JUG", "KETTLE", "JAR"]),
    ("Home Decor", ["CANDLE", "FRAME", "MIRROR", "VASE", "LAMP", "LIGHT", "HOLDER", "HANGING", "ORNAMENT", "BUNTING", "WICKER"]),
    ("Storage", ["BOX", "TIN", "CASE", "CONTAINER", "ORGANISER", "STORAGE"]),
    ("Fashion", ["BAG", "PURSE", "SCARF", "HAT", "UMBRELLA", "SOCK", "GLOVE", "SHAWL", "WAISTCOAT"]),
]

CUSTOMER_TYPES = ["Retail", "Wholesale", "Online"]
PAYMENT_METHODS = ["Card", "Cash", "Net Banking", "UPI"]


def assign_category(description: str) -> str:
    if not isinstance(description, str):
        return "Others"
    text = description.upper()
    for category, keywords in CATEGORY_RULES:
        if any(k in text for k in keywords):
            return category
    return "Others"


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.RandomState(SEED)
    out = df.copy()

    out["Category"] = out["Description"].map(assign_category)

    # Constant per-SKU stock level in [0, 500].
    stock_codes = out["StockCode"].dropna().unique()
    stock_map = dict(zip(stock_codes, rng.randint(0, 501, size=len(stock_codes))))
    out["Stock_Level"] = out["StockCode"].map(stock_map).fillna(0).astype(int)

    n = len(out)
    out["CustomerType"] = rng.choice(CUSTOMER_TYPES, size=n)
    out["PaymentMethod"] = rng.choice(PAYMENT_METHODS, size=n)
    return out


def main() -> None:
    raw = load_data(str(RAW_PATH))
    enriched = enrich(raw)
    enriched.to_pickle(ENRICHED_PATH)
    print(f"Saved enriched data to {ENRICHED_PATH} ({len(enriched):,} rows)")

    # Clean AFTER enrichment so duplicate detection sees all columns,
    # reproducing the original 803k-row table.
    cleaned = clean_data(enriched)
    save_processed(cleaned)
    print(f"Category distribution:\n{cleaned['Category'].value_counts()}")


if __name__ == "__main__":
    main()
