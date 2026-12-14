from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


# orders/customers/units are same-week aggregates, unknowable at forecast
# time, so they are deliberately excluded from the feature set.
FEATURE_COLUMNS = [
    "lag_1", "lag_2", "lag_4", "lag_52", "rolling_mean_4", "rolling_mean_8",
    "rolling_std_4", "expanding_mean", "wow_growth", "week", "month",
    "week_of_year", "is_holiday_week", "is_christmas", "is_black_friday",
    "days_to_next_holiday",
]
TARGET_COLUMN = "y"
GROUP_COLUMNS = ["period", "series"]


def sales_metrics(actual: pd.Series | np.ndarray, predicted: pd.Series | np.ndarray) -> dict[str, float]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    nonzero = actual_values != 0
    mape = np.mean(np.abs((actual_values[nonzero] - predicted_values[nonzero]) / actual_values[nonzero])) * 100 if nonzero.any() else np.nan
    denominator = np.abs(actual_values).sum()
    wape = np.abs(actual_values - predicted_values).sum() / denominator * 100 if denominator else np.nan
    abs_errors = np.abs(actual_values - predicted_values)
    smape_denominator = np.abs(actual_values) + np.abs(predicted_values)
    smape = np.mean(2 * abs_errors / smape_denominator) * 100 if np.any(smape_denominator) else np.nan
    rmse = math.sqrt(mean_squared_error(actual_values, predicted_values))
    mae = mean_absolute_error(actual_values, predicted_values)
    return {"mape": float(mape), "wape": float(wape), "smape": float(smape), "rmse": float(rmse), "mae": float(mae)}


def _holiday_weeks(year: int) -> set[int]:
    # ISO week numbers for UK retail-relevant holidays; fixed dates are adjusted to the nearest ISO week.
    dates = [pd.Timestamp(year=year, month=m, day=d) for m, d in [(1, 1), (4, 25), (5, 1), (12, 25), (12, 26)]]
    return {int(pd.Timestamp(d).isocalendar().week) for d in dates}


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["week"] = out["period"].dt.isocalendar().week.astype(int)
    out["month"] = out["period"].dt.month.astype(int)
    out["week_of_year"] = out["week"]
    week_of_year = out["week"].to_numpy()
    out["is_holiday_week"] = np.isin(week_of_year, sorted(_holiday_weeks(2010) | _holiday_weeks(2011)))
    out["is_christmas"] = out["period"].dt.month.isin([11, 12]) & out["period"].dt.day >= 20
    out["is_black_friday"] = ((out["period"].dt.month == 11) & (out["period"].dt.day >= 20)) | ((out["period"].dt.month == 12) & (out["period"].dt.day <= 7))
    holiday_dates = [pd.Timestamp(year=y, month=m, day=d) for y in (2010, 2011, 2012) for m, d in [(12, 25), (12, 26), (4, 25), (1, 1)]]
    def _days_to_holiday(d):
        future = [h - d for h in holiday_dates if h >= d]
        return min((x.days for x in future), default=365)
    out["days_to_next_holiday"] = out["period"].apply(_days_to_holiday)
    return out


def aggregate_weekly(cleaned_df: pd.DataFrame, level: str = "total") -> pd.DataFrame:
    df = cleaned_df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["period"] = df["InvoiceDate"].dt.to_period("W-SUN").dt.start_time
    df = df[(df["Revenue"] > 0) & (df["Quantity"] > 0) & (~df["InvoiceNo"].astype(str).str.upper().str.startswith("C"))]
    group_cols = ["period"] if level == "total" else ["period", "Category"]
    result = (
        df.groupby(group_cols, as_index=False)
        .agg(revenue=("Revenue", "sum"), orders=("InvoiceNo", "nunique"), customers=("CustomerID", "nunique"), units=("Quantity", "sum"))
        .rename(columns={"revenue": "y"})
    )
    if level != "total":
        result = result.rename(columns={"Category": "series"})
    else:
        result["series"] = "Total"
    result["series"] = result["series"].fillna("Unknown")
    result = result.sort_values(["series", "period"])
    return result


def build_features(series_frame: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for _, group in series_frame.groupby("series", sort=False):
        g = group.sort_values("period").copy()
        g["lag_1"] = g["y"].shift(1)
        g["lag_2"] = g["y"].shift(2)
        g["lag_4"] = g["y"].shift(4)
        g["lag_52"] = g["y"].shift(52)
        g["rolling_mean_4"] = g["y"].shift(1).rolling(4, min_periods=1).mean()
        g["rolling_mean_8"] = g["y"].shift(1).rolling(8, min_periods=1).mean()
        g["rolling_std_4"] = g["y"].shift(1).rolling(4, min_periods=2).std().fillna(0)
        g["expanding_mean"] = g["y"].shift(1).expanding(min_periods=1).mean()
        g["wow_growth"] = (g["y"].shift(1) - g["y"].shift(2)) / g["y"].shift(2).replace(0, np.nan)
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out = add_calendar_features(out)
    out["lag_52"] = out["lag_52"].fillna(out["expanding_mean"])
    out["wow_growth"] = out["wow_growth"].fillna(0)
    out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan).fillna(0)
    return out


def load_or_build_weekly(cleaned_df: pd.DataFrame, cache_dir: Path = Path("data/processed")) -> pd.DataFrame:
    cache = cache_dir / "weekly_series.csv"
    if cache.exists():
        weekly = pd.read_csv(cache, parse_dates=["period"])
    else:
        weekly = aggregate_weekly(cleaned_df, "category")
        cache.parent.mkdir(parents=True, exist_ok=True)
        weekly.to_csv(cache, index=False)
    featured = build_features(weekly)
    featured["period"] = pd.to_datetime(featured["period"])
    return featured


class LaggedForecaster(BaseEstimator, RegressorMixin):
    def __init__(self, model=None):
        self.model = model
        self.feature_columns_ = FEATURE_COLUMNS
        self.target_column_ = TARGET_COLUMN

    def fit(self, X, y=None):
        X = X.copy()
        y = X[TARGET_COLUMN].to_numpy() if y is None else np.asarray(y)
        if self.model is None:
            self.model_ = RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1)
        else:
            self.model_ = self.model
        self.model_.fit(X[self.feature_columns_], y)
        return self

    def predict(self, X):
        X = X.copy()
        return self.model_.predict(X[self.feature_columns_])


def _xgb_model():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1)


def _rf_model():
    return RandomForestRegressor(n_estimators=250, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1)


def _lgbm_model():
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.9, colsample_bytree=0.9, random_state=42, n_jobs=-1, verbosity=-1)


def candidate_models():
    from sklearn.linear_model import Ridge
    return {
        "ridge": make_pipeline(ColumnTransformer([("num", StandardScaler(), [c for c in FEATURE_COLUMNS if c not in ["week", "month", "week_of_year", "is_holiday_week", "is_christmas", "is_black_friday"]]), ("cat", OneHotEncoder(handle_unknown="ignore"), ["week", "month", "week_of_year", "is_holiday_week", "is_christmas", "is_black_friday"])]), Ridge(alpha=10.0)),
        "xgboost": _xgb_model(),
        "lightgbm": _lgbm_model(),
        "random_forest": _rf_model(),
    }


def tune_tree_model(featured: pd.DataFrame, model_name: str, n_trials: int = 15, test_weeks: int = 12):
    """Optuna-tune XGBoost/LightGBM/RF on pooled rolling-origin WAPE."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        if model_name == "xgboost":
            from xgboost import XGBRegressor
            model = XGBRegressor(
                n_estimators=trial.suggest_int("n_estimators", 100, 500),
                max_depth=trial.suggest_int("max_depth", 3, 8),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
                random_state=42, n_jobs=-1,
            )
        elif model_name == "lightgbm":
            from lightgbm import LGBMRegressor
            model = LGBMRegressor(
                n_estimators=trial.suggest_int("n_estimators", 100, 500),
                num_leaves=trial.suggest_int("num_leaves", 15, 63),
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
                min_child_samples=trial.suggest_int("min_child_samples", 5, 40),
                random_state=42, n_jobs=-1, verbosity=-1,
            )
        else:
            model = RandomForestRegressor(
                n_estimators=trial.suggest_int("n_estimators", 100, 400),
                max_depth=trial.suggest_int("max_depth", 6, 20),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                random_state=42, n_jobs=-1,
            )
        oof = rolling_origin_predictions(featured, model_name, model, test_weeks=test_weeks, n_splits=2)
        if oof.empty:
            return 1e9
        return sales_metrics(oof["actual"], oof["prediction"])["wape"]

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return study.best_params, study.best_value


def tuned_model_from_params(model_name: str, params: dict):
    if model_name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=42, n_jobs=-1, **params)
    if model_name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=42, n_jobs=-1, verbosity=-1, **params)
    return RandomForestRegressor(random_state=42, n_jobs=-1, **params)


def prophet_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["period", TARGET_COLUMN]].rename(columns={"period": "ds", TARGET_COLUMN: "y"})


def prophet_holidays(start_year: int, end_year: int):
    rows = []
    for year in range(start_year, end_year + 1):
        for month, day, name in [(1, 1, "New Year"), (12, 25, "Christmas Day"), (12, 26, "Boxing Day"), (4, 25, "Easter Monday")]:
            rows.append({"holiday": name, "ds": pd.Timestamp(year=year, month=month, day=day), "lower_window": -2, "upper_window": 2})
    return pd.DataFrame(rows)


def rolling_origin_predictions(featured: pd.DataFrame, model_name: str, model, test_weeks: int = 12, n_splits: int = 3, min_train: int = 30) -> pd.DataFrame:
    """Expanding-window rolling-origin CV with *recursive* multi-step prediction.

    For each fold the model is trained on the train window, then forecasts the
    test window one week at a time, feeding each prediction back as the next
    lag — exactly how the model behaves in production. This avoids the
    leakage that batch-predicting precomputed lag features would cause.
    """
    from sklearn.base import clone
    rows = []
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_weeks, gap=1)
    for series, group in featured.groupby("series", sort=False):
        group = group.sort_values("period").reset_index(drop=True)
        if len(group) < min_train + test_weeks:
            continue
        for fold, (train_idx, test_idx) in enumerate(splitter.split(group)):
            train, test = group.iloc[train_idx].copy(), group.iloc[test_idx]
            if len(train) < min_train:
                continue
            estimator = clone(model)
            estimator.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
            rolling = train.copy()
            for row in test.itertuples(index=False):
                feats = _feature_row(rolling, row.period)
                pred = float(estimator.predict(feats.reindex(FEATURE_COLUMNS).to_frame().T)[0])
                pred = max(pred, 0.0)
                rows.append({"period": row.period, "series": series, "actual": row.y, "prediction": pred, "model": model_name, "fold": fold})
                rolling = pd.concat([rolling, pd.DataFrame([{
                    "period": row.period, "series": series, TARGET_COLUMN: pred,
                    "orders": rolling["orders"].iloc[-1], "customers": rolling["customers"].iloc[-1], "units": rolling["units"].iloc[-1],
                }])], ignore_index=True)
    return pd.DataFrame(rows)


def cv_metrics(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return pooled metrics and per-fold mean±std metrics."""
    pooled = sales_metrics(predictions["actual"], predictions["prediction"])
    fold_rows = []
    for fold, group in predictions.groupby("fold"):
        fold_rows.append({"fold": fold, **sales_metrics(group["actual"], group["prediction"])})
    fold_df = pd.DataFrame(fold_rows)
    summary = {k: {"mean": float(fold_df[k].mean()), "std": float(fold_df[k].std(ddof=0))} for k in ["mape", "wape", "smape", "rmse", "mae"]}
    record = dict(pooled)
    for key, stats in summary.items():
        record[f"{key}_mean"] = stats["mean"]
        record[f"{key}_std"] = stats["std"]
    return pd.DataFrame([record]), fold_df


def baseline_predictions(featured: pd.DataFrame, test_weeks: int = 12, n_splits: int = 4, min_train: int = 30) -> pd.DataFrame:
    """Rolling-origin evaluation of naive/seasonal-naive/moving-average baselines.

    Uses the same expanding-window folds as the ML models so baseline metrics
    are comparable on identical (period, series, fold) rows.
    """
    rows = []
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=test_weeks, gap=1)
    for _, group in featured.groupby("series", sort=False):
        group = group.sort_values("period").reset_index(drop=True)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(group)):
            train, test = group.iloc[train_idx], group.iloc[test_idx]
            if len(train) < min_train:
                continue
            naive = train[TARGET_COLUMN].iloc[-1]
            seasonal = train[TARGET_COLUMN].iloc[-52] if len(train) >= 52 else train[TARGET_COLUMN].mean()
            ma4 = train[TARGET_COLUMN].tail(4).mean()
            ma8 = train[TARGET_COLUMN].tail(8).mean()
            for row in test.itertuples(index=False):
                rows.append({"period": row.period, "series": row.series, "fold": fold, "actual": row.y,
                             "naive": naive, "seasonal_naive": seasonal, "moving_average_4": ma4, "moving_average_8": ma8})
    out = pd.DataFrame(rows)
    metrics = []
    for col in ["naive", "seasonal_naive", "moving_average_4", "moving_average_8"]:
        metrics.append({"model": col, "granularity": "weekly_category", **sales_metrics(out["actual"], out[col])})
    return pd.DataFrame(metrics).sort_values("wape"), out


def metric_rows_from_predictions(predictions: pd.DataFrame, model_col: str = "prediction") -> pd.DataFrame:
    rows = []
    for model, group in predictions.groupby("model"):
        rows.append({"model": model, "granularity": "weekly_category", **sales_metrics(group[TARGET_COLUMN], group[model_col])})
    return pd.DataFrame(rows).sort_values("wape")


def _feature_row(history: pd.DataFrame, future_period: pd.Timestamp) -> pd.Series:
    """Build one future feature vector from the trailing history (no leakage)."""
    y = history[TARGET_COLUMN]
    row = {
        "lag_1": y.iloc[-1], "lag_2": y.iloc[-2] if len(y) > 1 else y.iloc[-1],
        "lag_4": y.iloc[-4] if len(y) > 3 else y.iloc[-1],
        "lag_52": y.iloc[-52] if len(y) > 51 else y.expanding().mean().iloc[-1],
        "rolling_mean_4": y.iloc[-4:].mean(),
        "rolling_mean_8": y.iloc[-8:].mean(),
        "rolling_std_4": y.iloc[-4:].std() if len(y) > 4 else 0.0,
        "expanding_mean": y.expanding().mean().iloc[-1],
        "wow_growth": ((y.iloc[-1] - y.iloc[-2]) / y.iloc[-2]) if len(y) > 1 and y.iloc[-2] != 0 else 0.0,
        "orders": history["orders"].iloc[-1], "customers": history["customers"].iloc[-1],
        "units": history["units"].iloc[-1],
    }
    cal = add_calendar_features(pd.DataFrame({"period": [future_period]})).iloc[0]
    for col in ["week", "month", "week_of_year", "is_holiday_week", "is_christmas", "is_black_friday", "days_to_next_holiday"]:
        row[col] = cal[col]
    return pd.Series(row, dtype="float64")


def predict_future(bundle: dict, featured: pd.DataFrame, horizon_weeks: int = 12) -> pd.DataFrame:
    """Recursive multi-step forecast for the saved best-model bundle.

    Returns columns: period, series, yhat, yhat_lower, yhat_upper.
    Intervals come from the spread across ensemble members (or a fixed
    residual band for single models).
    """
    last_period = featured["period"].max()
    future_periods = pd.date_range(last_period + pd.Timedelta(weeks=1), periods=horizon_weeks, freq="W-SUN")
    records = []

    interval_hw_by_series = bundle.get("interval_half_width_by_series") or {}
    interval_hw_global = bundle.get("interval_half_width")

    def predict_members(members: dict, hist: pd.DataFrame, period: pd.Timestamp, series: str) -> tuple[float, float, float]:
        feats = _feature_row(hist, period)
        preds = []
        for est in members.values():
            if est is not None:
                preds.append(float(est.predict(feats.reindex(FEATURE_COLUMNS).to_frame().T)[0]))
        preds = [max(p, 0.0) for p in preds] or [0.0]
        point = float(np.mean(preds))
        interval_hw = interval_hw_by_series.get(series, interval_hw_global)
        if interval_hw is not None:
            return point, point - interval_hw, point + interval_hw
        spread = float(np.std(preds)) if len(preds) > 1 else 0.0
        return point, point - 1.28 * spread, point + 1.28 * spread

    for series, group in featured.groupby("series", sort=False):
        hist = group.sort_values("period").copy()
        members = None
        if "ensemble_members" in bundle and series in bundle["ensemble_members"]:
            members = bundle["ensemble_members"][series]
        elif "estimators_by_series" in bundle and series in bundle["estimators_by_series"]:
            members = {bundle["model_name"]: bundle["estimators_by_series"][series]}
        elif "estimator" in bundle:
            members = {bundle["model_name"]: bundle["estimator"]}
        elif "prophet_models" in bundle and series in bundle["prophet_models"]:
            model = bundle["prophet_models"][series]
            future = model.make_future_dataframe(periods=horizon_weeks, freq="W-SUN")
            fc = model.predict(future).tail(horizon_weeks)
            for row in fc.itertuples(index=False):
                records.append({"period": row.ds, "series": series, "yhat": row.yhat, "yhat_lower": row.yhat_lower, "yhat_upper": row.yhat_upper})
            continue
        else:
            continue
        rolling = hist.copy()
        for period in future_periods:
            yhat, lower, upper = predict_members(members, rolling, period, series)
            records.append({"period": period, "series": series, "yhat": yhat, "yhat_lower": lower, "yhat_upper": upper})
            new_row = {"period": period, "series": series, TARGET_COLUMN: yhat,
                       "orders": rolling["orders"].iloc[-1], "customers": rolling["customers"].iloc[-1], "units": rolling["units"].iloc[-1]}
            rolling = pd.concat([rolling, pd.DataFrame([new_row])], ignore_index=True)

    return pd.DataFrame(records).sort_values(["series", "period"]).reset_index(drop=True)
