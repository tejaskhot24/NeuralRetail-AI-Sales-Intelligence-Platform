from functools import lru_cache
from pathlib import Path
from typing import Annotated

import pandas as pd
from fastapi import APIRouter, Body, FastAPI, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from .core import (
    daily_demand_frame,
    dashboard_summary,
    load_cleaned_data,
    load_inventory_status,
    load_prophet_model,
    load_churn_model,
    processed_path,
)
from .db import engine, init_db

try:
    from .forecasting import aggregate_weekly, build_features, predict_future
except ImportError:  # pragma: no cover
    from forecasting import aggregate_weekly, build_features, predict_future


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"


app = FastAPI(
    title="NeuralRetail API",
    version="1.0.0",
    description="FastAPI service for forecasting, churn scoring, inventory summaries, and dashboard summaries.",
)

router = APIRouter(tags=["NeuralRetail"])


class ForecastRequest(BaseModel):
    horizon_days: int = Field(default=30, ge=1, le=365)


class WeeklyForecastRequest(BaseModel):
    horizon_weeks: int = Field(default=12, ge=1, le=104)


class ForecastPoint(BaseModel):
    ds: str
    yhat: float
    yhat_lower: float
    yhat_upper: float


class ForecastResponse(BaseModel):
    model: str
    horizon_days: int
    forecast: list[ForecastPoint]


class ChurnCustomerInput(BaseModel):
    customer_id: int | str
    recency: int = Field(ge=0)
    frequency: int = Field(ge=0)
    monetary: float = Field(ge=0)


class ChurnRequest(BaseModel):
    customers: list[ChurnCustomerInput]
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class ChurnPrediction(BaseModel):
    customer_id: int | str
    churn_probability: float
    churn_label: int


class ChurnResponse(BaseModel):
    model: str
    threshold: float
    predictions: list[ChurnPrediction]


class InventoryOverride(BaseModel):
    stock_code: str
    current_stock: int = Field(ge=0)


class InventoryRequest(BaseModel):
    overrides: list[InventoryOverride] = Field(default_factory=list)


class InventoryItem(BaseModel):
    StockCode: str
    ProductName: str | None = None
    AverageDailyDemand: float
    ReorderPoint: float
    SafetyStock: float
    CurrentStock: int
    StockStatus: str


class InventoryResponse(BaseModel):
    items: list[InventoryItem]


class DashboardResponse(BaseModel):
    total_revenue: float
    total_customers: int
    churn_rate: float
    top_product: str
    low_stock_items: int
    artifacts_available: dict[str, bool]


class HealthResponse(BaseModel):
    status: str
    database_connected: bool
    artifacts_available: dict[str, bool]


def _artifact_path(name: str) -> Path:
    return MODELS_DIR / name


@lru_cache(maxsize=1)
def _artifact_status() -> dict[str, bool]:
    return {
        "prophet_model": _artifact_path("prophet_model.pkl").exists(),
        "churn_model": _artifact_path("churn_model.pkl").exists(),
        "kmeans_model": _artifact_path("kmeans_model.pkl").exists(),
        "cleaned_data": processed_path("cleaned_data.csv").exists(),
        "customer_segments": processed_path("customer_segments.csv").exists(),
        "inventory_status": processed_path("inventory_status.csv").exists(),
    }


@app.on_event("startup")
def startup_event() -> None:
    init_db()


def _database_connected() -> bool:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", database_connected=_database_connected(), artifacts_available=_artifact_status())


@router.post("/forecast", response_model=ForecastResponse)
def forecast(request: Annotated[ForecastRequest, Body(...)]) -> ForecastResponse:
    cleaned_df = load_cleaned_data()
    model = load_prophet_model()

    daily_demand = daily_demand_frame(cleaned_df)

    future = model.make_future_dataframe(periods=request.horizon_days)
    forecast_df = model.predict(future).tail(request.horizon_days)

    forecast_points = [
        ForecastPoint(
            ds=row.ds.isoformat(),
            yhat=float(row.yhat),
            yhat_lower=float(row.yhat_lower),
            yhat_upper=float(row.yhat_upper),
        )
        for row in forecast_df.itertuples(index=False)
    ]

    return ForecastResponse(
        model="Prophet",
        horizon_days=request.horizon_days,
        forecast=forecast_points,
    )


@lru_cache(maxsize=1)
def _weekly_feature_frame() -> "pd.DataFrame":
    cleaned_df = load_cleaned_data()
    weekly = aggregate_weekly(cleaned_df, level="category")
    return build_features(weekly)


@lru_cache(maxsize=1)
def _best_forecast_bundle():
    bundle_path = MODELS_DIR / "best_forecast_model.pkl"
    if not bundle_path.exists():
        return None
    import pickle
    with bundle_path.open("rb") as fh:
        return pickle.load(fh)


@router.post("/forecast/weekly", response_model=ForecastResponse)
def forecast_weekly(request: Annotated[WeeklyForecastRequest, Body(...)]) -> ForecastResponse:
    bundle = _best_forecast_bundle()
    if bundle is None:
        raise HTTPException(status_code=503, detail="best_forecast_model.pkl not trained yet")

    featured = _weekly_feature_frame()
    forecast_df = predict_future(bundle, featured, horizon_weeks=request.horizon_weeks)
    total = (
        forecast_df.groupby("period", as_index=False)[["yhat", "yhat_lower", "yhat_upper"]]
        .sum()
        .sort_values("period")
    )

    forecast_points = [
        ForecastPoint(
            ds=row.period.isoformat(),
            yhat=float(row.yhat),
            yhat_lower=float(row.yhat_lower),
            yhat_upper=float(row.yhat_upper),
        )
        for row in total.itertuples(index=False)
    ]

    return ForecastResponse(
        model=str(bundle.get("model_name", "ensemble")),
        horizon_days=request.horizon_weeks * 7,
        forecast=forecast_points,
    )


@router.post("/churn", response_model=ChurnResponse)
def churn(request: Annotated[ChurnRequest, Body(...)]) -> ChurnResponse:
    model = load_churn_model()
    input_df = pd.DataFrame([customer.model_dump() for customer in request.customers])
    feature_df = input_df[["recency", "frequency", "monetary"]].rename(
        columns={"recency": "Recency", "frequency": "Frequency", "monetary": "Monetary"}
    )

    churn_probability = model.predict_proba(feature_df)[:, 1]
    predictions = [
        ChurnPrediction(
            customer_id=row.customer_id,
            churn_probability=float(probability),
            churn_label=int(probability >= request.threshold),
        )
        for row, probability in zip(input_df.itertuples(index=False), churn_probability, strict=True)
    ]

    return ChurnResponse(model="XGBoostClassifier", threshold=request.threshold, predictions=predictions)


@router.post("/inventory", response_model=InventoryResponse)
def inventory(request: Annotated[InventoryRequest, Body(...)]) -> InventoryResponse:
    inventory_df = load_inventory_status().copy()
    override_df = pd.DataFrame([item.model_dump() for item in request.overrides])

    if not override_df.empty:
        inventory_df = inventory_df.drop(columns=["CurrentStock"], errors="ignore").merge(
            override_df,
            how="left",
            left_on="StockCode",
            right_on="stock_code",
        )
        inventory_df["CurrentStock"] = inventory_df["current_stock"].fillna(inventory_df.get("CurrentStock", 0)).astype(int)
        inventory_df = inventory_df.drop(columns=["stock_code", "current_stock"], errors="ignore")

    inventory_df["StockStatus"] = inventory_df.apply(
        lambda row: "Low Stock" if row["CurrentStock"] < row["ReorderPoint"] else "OK",
        axis=1,
    )

    items = [InventoryItem(**record) for record in inventory_df.to_dict(orient="records")]
    return InventoryResponse(items=items)


@router.get("/dashboard", response_model=DashboardResponse)
def dashboard() -> DashboardResponse:
    summary = dashboard_summary()
    return DashboardResponse(**summary, artifacts_available=_artifact_status())


app.include_router(router)
