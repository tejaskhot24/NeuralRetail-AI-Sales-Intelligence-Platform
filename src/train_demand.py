from pathlib import Path
import pickle
import math

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_squared_error

from data_prep import clean_data, load_data, save_processed


mlflow.set_experiment("NeuralRetail")


def load_daily_demand(file_path: str = "data/processed/cleaned_data.csv") -> pd.DataFrame:
    """Load cleaned data and aggregate daily revenue for Prophet."""

    data_path = Path(file_path)
    if data_path.exists():
        cleaned_df = pd.read_csv(data_path)
    else:
        print(f"Building processed data from raw workbook (data/raw/online_retail_II.xlsx)...")
        raw_df = load_data("data/raw/online_retail_II.xlsx")
        cleaned_df = clean_data(raw_df)
        save_processed(cleaned_df)

    cleaned_df["InvoiceDate"] = pd.to_datetime(cleaned_df["InvoiceDate"])

    # Prophet expects a dataframe with ds for datestamps and y for the target series.
    daily_demand = (
        cleaned_df.assign(ds=cleaned_df["InvoiceDate"].dt.normalize())
        .groupby("ds", as_index=False)["Revenue"]
        .sum()
        .rename(columns={"Revenue": "y"})
        .sort_values("ds")
    )

    return daily_demand


def train_test_split_time_series(daily_demand: pd.DataFrame, test_days: int = 30):
    """Split the time series into train and test sets using the last N days as test."""

    train_df = daily_demand.iloc[:-test_days].copy()
    test_df = daily_demand.iloc[-test_days:].copy()
    return train_df, test_df


def compute_metrics(actual: pd.Series, predicted: pd.Series):
    """Calculate MAPE and RMSE for the forecast evaluation."""

    # MAPE measures the average percentage error, which makes it easy to interpret forecast accuracy across different revenue levels.
    # Lower MAPE means the predictions are closer to the actual values relative to the size of the target.
    actual_values = actual.to_numpy()
    predicted_values = predicted.to_numpy()

    non_zero_mask = actual_values != 0
    mape = (abs((actual_values[non_zero_mask] - predicted_values[non_zero_mask]) / actual_values[non_zero_mask]).mean()) * 100
    rmse = math.sqrt(mean_squared_error(actual_values, predicted_values))
    return mape, rmse


def save_forecast_plot(history: pd.DataFrame, forecast: pd.DataFrame, output_path: str = "reports/demand_forecast.png") -> None:
    """Save a plot of the historical demand and the forecast with confidence intervals."""

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))
    plt.plot(history["ds"], history["y"], label="Actual Revenue", color="black")
    plt.plot(forecast["ds"], forecast["yhat"], label="Forecast", color="steelblue")
    plt.fill_between(
        forecast["ds"],
        forecast["yhat_lower"],
        forecast["yhat_upper"],
        color="steelblue",
        alpha=0.2,
        label="Confidence Interval",
    )
    plt.axvline(history["ds"].max(), color="gray", linestyle="--", label="Train/Test Split")
    plt.title("Prophet Demand Forecast")
    plt.xlabel("Date")
    plt.ylabel("Daily Revenue")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()


def main() -> None:
    """Train a Prophet demand model and save evaluation outputs."""

    with mlflow.start_run(run_name="demand_forecast"):
        daily_demand = load_daily_demand()
        train_df, test_df = train_test_split_time_series(daily_demand, test_days=30)

        model = Prophet()
        model.fit(train_df)

        # Predict the full history plus the 30-day test period and 30 extra days ahead.
        future = model.make_future_dataframe(periods=60)
        forecast = model.predict(future)

        test_forecast = forecast[forecast["ds"].isin(test_df["ds"])]
        mape, rmse = compute_metrics(test_df["y"], test_forecast["yhat"])

        model_path = Path("models/prophet_model.pkl")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with model_path.open("wb") as model_file:
            pickle.dump(model, model_file)

        save_forecast_plot(daily_demand, forecast, output_path="reports/demand_forecast.png")

        mlflow.log_params(
            {
                "test_days": 30,
                "model_type": "Prophet",
            }
        )
        mlflow.log_metrics(
            {
                "mape": mape,
                "rmse": rmse,
            }
        )
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact("reports/demand_forecast.png")

        print(f"Saved Prophet model to {model_path}")
        print("MAPE: {:.2f}%".format(mape))
        print("RMSE: {:.2f}".format(rmse))
        print("Saved forecast plot to reports/demand_forecast.png")


if __name__ == "__main__":
    main()
