from pathlib import Path

import pandas as pd


def load_data(file_path: str = "data/raw/online_retail_II.xlsx") -> pd.DataFrame:
    """Load and combine the Online Retail sheets into one dataframe."""

    # Resolve the workbook path relative to the project root.
    workbook_path = Path(file_path)

    # Read the sheet into a dataframe.
    xl = pd.ExcelFile(workbook_path)
    sheet_names = [s for s in xl.sheet_names if 'Year' in s or '2010' in s or '2011' in s]
    
    if len(sheet_names) > 1:
        dfs = [pd.read_excel(workbook_path, sheet_name=s) for s in sheet_names]
        combined_data = pd.concat(dfs, ignore_index=True)
    else:
        combined_data = pd.read_excel(workbook_path, sheet_name=sheet_names[0] if sheet_names else 0)

    # Normalize the source schema so downstream code can rely on stable column names.
    rename_map = {}
    if "Customer ID" in combined_data.columns:
        rename_map["Customer ID"] = "CustomerID"
    if "Invoice" in combined_data.columns:
        rename_map["Invoice"] = "InvoiceNo"
    if rename_map:
        combined_data = combined_data.rename(columns=rename_map)

    # Basic logging so it is easy to confirm the load worked.
    print(f"Loaded {len(combined_data):,} rows from {workbook_path}.")

    return combined_data


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw retail data and add a revenue column."""

    cleaned_df = df.copy()

    # Handle the dataset's original column spelling if the caller passes raw data directly.
    if "CustomerID" not in cleaned_df.columns and "Customer ID" in cleaned_df.columns:
        cleaned_df = cleaned_df.rename(columns={"Customer ID": "CustomerID"})
    if "InvoiceNo" not in cleaned_df.columns and "Invoice" in cleaned_df.columns:
        cleaned_df = cleaned_df.rename(columns={"Invoice": "InvoiceNo"})

    # CustomerID is needed to understand who made each purchase, so rows without it are not useful for customer analysis.
    cleaned_df = cleaned_df.dropna(subset=["CustomerID"])

    # Duplicate rows can inflate counts and revenue, so remove them before analysis.
    cleaned_df = cleaned_df.drop_duplicates()

    # Cancelled invoices usually represent returns or voided orders, which should not be treated as normal sales.
    cleaned_df = cleaned_df[~cleaned_df["InvoiceNo"].astype(str).str.startswith("C")]

    # Non-positive quantity or price values can distort sales metrics, so keep only valid transactions.
    cleaned_df = cleaned_df[(cleaned_df["Quantity"] > 0) & (cleaned_df["Price"] > 0)]

    # Convert InvoiceDate to datetime so time-based analysis and sorting work correctly.
    cleaned_df["InvoiceDate"] = pd.to_datetime(cleaned_df["InvoiceDate"])

    # Revenue is the core sales measure for each row, so compute it explicitly for later reporting and modeling.
    cleaned_df["Revenue"] = cleaned_df["Quantity"] * cleaned_df["Price"]

    return cleaned_df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add transaction-level date features to the dataframe."""

    featured_df = df.copy()

    # Make sure InvoiceDate is a datetime field before extracting calendar features.
    featured_df["InvoiceDate"] = pd.to_datetime(featured_df["InvoiceDate"])

    # Calendar features help with trend, seasonality, and day-of-week analysis.
    featured_df["Year"] = featured_df["InvoiceDate"].dt.year
    featured_df["Month"] = featured_df["InvoiceDate"].dt.month
    featured_df["Day"] = featured_df["InvoiceDate"].dt.day
    featured_df["Weekday"] = featured_df["InvoiceDate"].dt.day_name()

    # Weekend behavior can differ from weekday behavior in retail, so track it separately.
    featured_df["IsWeekend"] = featured_df["InvoiceDate"].dt.dayofweek >= 5

    return featured_df


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Build customer-level RFM features from transaction data."""

    rfm_source = df.copy()
    rfm_source["InvoiceDate"] = pd.to_datetime(rfm_source["InvoiceDate"])

    # RFM summarizes customer behavior: Recency shows how recently a customer bought, Frequency shows how often they buy, and Monetary shows how much they spend.
    # These features are useful for customer segmentation and identifying high-value or at-risk customers.
    reference_date = rfm_source["InvoiceDate"].max() + pd.Timedelta(days=1)

    customer_rfm = (
        rfm_source.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda dates: (reference_date - dates.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("Revenue", "sum"),
        )
        .reset_index()
    )

    return customer_rfm


def save_processed(df: pd.DataFrame) -> None:
    """Save the cleaned dataframe to the processed data folder."""

    output_path = Path("data/processed/cleaned_data.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Saved cleaned data to {output_path}.")
