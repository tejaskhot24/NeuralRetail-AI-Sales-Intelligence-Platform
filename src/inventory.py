from pathlib import Path

import numpy as np
import pandas as pd


def build_inventory_status(file_path: str = "data/processed/cleaned_data.csv") -> pd.DataFrame:
    """Build a simple inventory status table from cleaned transaction data."""

    cleaned_df = pd.read_csv(file_path)
    cleaned_df["InvoiceDate"] = pd.to_datetime(cleaned_df["InvoiceDate"])

    # EOQ is a classic inventory planning idea that balances ordering cost and holding cost.
    # This script does not compute EOQ directly; instead, it uses simple reorder-point logic as a practical rule-based baseline.
    lead_time_days = 7

    # Use the full observation window to estimate average daily demand for each product.
    total_observation_days = cleaned_df["InvoiceDate"].dt.normalize().nunique()

    inventory_status = (
        cleaned_df.groupby("StockCode", as_index=False)
        .agg(
            TotalDemand=("Quantity", "sum"),
            ProductName=("Description", "first"),
        )
    )

    # Average daily demand is the expected quantity sold per day over the historical window.
    inventory_status["AverageDailyDemand"] = inventory_status["TotalDemand"] / total_observation_days

    # Reorder point is the demand expected during lead time, so it gives a simple trigger for replenishment.
    inventory_status["ReorderPoint"] = inventory_status["AverageDailyDemand"] * lead_time_days

    # Safety stock adds a small buffer to reduce the chance of running out when demand varies.
    inventory_status["SafetyStock"] = inventory_status["AverageDailyDemand"] * 3

    # Simulate a current stock level so the report can flag items that need replenishment.
    rng = np.random.default_rng(42)
    simulated_stock = rng.integers(low=0, high=np.maximum(1, np.ceil(inventory_status["ReorderPoint"] * 2).astype(int) + 1))
    inventory_status["CurrentStock"] = simulated_stock

    # Flag products as low stock when on-hand inventory is below the reorder point.
    inventory_status["StockStatus"] = np.where(
        inventory_status["CurrentStock"] < inventory_status["ReorderPoint"],
        "Low Stock",
        "OK",
    )

    return inventory_status[[
        "StockCode",
        "ProductName",
        "AverageDailyDemand",
        "ReorderPoint",
        "SafetyStock",
        "CurrentStock",
        "StockStatus",
    ]]


def save_inventory_status(df: pd.DataFrame) -> None:
    """Save the inventory status table to the processed data folder."""

    output_path = Path("data/processed/inventory_status.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved inventory status to {output_path}.")


def main() -> None:
    """Generate the inventory status report."""

    inventory_status = build_inventory_status()
    save_inventory_status(inventory_status)

    print(inventory_status.head())


if __name__ == "__main__":
    main()
