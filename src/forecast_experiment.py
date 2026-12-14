"""Rigorous demand-forecasting experiment for NeuralRetail.

Compares naive/seasonal-naive/moving-average baselines, Prophet, and tree
models on weekly revenue aggregated by product category, using rolling-origin
time-series validation. Writes comparison tables, diagnostic plots, SHAP
summary, and logs everything to MLflow.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_prep import clean_data, load_data, save_processed
from enrich_data import ENRICHED_PATH, enrich
from forecasting import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    baseline_predictions,
    candidate_models,
    cv_metrics,
    load_or_build_weekly,
    prophet_frame,
    prophet_holidays,
    rolling_origin_predictions,
    sales_metrics,
)

mlflow.set_experiment("NeuralRetail")

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_CANDIDATES = [
    BASE_DIR / "data" / "raw" / "online_retail_II.xlsx",
    BASE_DIR.parent / "data" / "raw" / "online_retail_II.xlsx",
]
REPORTS_DIR = BASE_DIR / "reports"
TEST_WEEKS = 12
N_SPLITS = 4


def load_raw() -> pd.DataFrame:
    for path in RAW_CANDIDATES:
        if path.exists():
            return load_data(str(path))
    raise FileNotFoundError(f"Raw workbook not found. Tried: {RAW_CANDIDATES}")


def evaluate_prophet(featured: pd.DataFrame, test_weeks: int = TEST_WEEKS) -> pd.DataFrame:
    """Hold out the last `test_weeks` per series and forecast with Prophet."""
    rows = []
    for series, group in featured.groupby("series", sort=False):
        group = group.sort_values("period").reset_index(drop=True)
        train = prophet_frame(group.iloc[:-test_weeks])
        test = group.iloc[-test_weeks:]
        if len(train) < 60:
            continue
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            holidays=prophet_holidays(train["ds"].dt.year.min(), train["ds"].dt.year.max()),
            changepoint_prior_scale=0.05,
        )
        model.fit(train)
        future = model.make_future_dataframe(periods=test_weeks, freq="W-SUN")
        pred = model.predict(future).tail(test_weeks)
        actual = test[TARGET_COLUMN].to_numpy()
        forecast = pred["yhat"].to_numpy()
        for i, row in enumerate(test.itertuples(index=False)):
            rows.append({
                "period": row.period, "series": series, "actual": actual[i],
                "prediction": forecast[i], "lower": pred["yhat_lower"].iloc[i], "upper": pred["yhat_upper"].iloc[i],
                "model": "prophet",
            })
    out = pd.DataFrame(rows)
    metrics = {"model": "prophet", "granularity": "weekly_category", **sales_metrics(out["actual"], out["prediction"])}
    return pd.DataFrame([metrics]), out


def evaluate_ml_candidates(featured: pd.DataFrame, test_weeks: int = TEST_WEEKS) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Rolling-origin CV for each ML candidate; returns metrics and OOF predictions."""
    records, oof_by_model = [], {}
    for model_name, model in candidate_models().items():
        oof = rolling_origin_predictions(featured, model_name, model, test_weeks=test_weeks, n_splits=N_SPLITS)
        if oof.empty:
            continue
        pooled, _folds = cv_metrics(oof)
        records.append({"model": model_name, "granularity": "weekly_category", **pooled.to_dict(orient="records")[0]})
        oof_by_model[model_name] = oof
        oof.to_csv(REPORTS_DIR / f"oof_{model_name}.csv", index=False)
    return pd.DataFrame(records).sort_values("wape"), oof_by_model


def ensemble_predictions(pred_frames: list[pd.DataFrame], k: int = 3) -> pd.DataFrame:
    """Average the top-k model predictions per (series, period, fold)."""
    merged = None
    for i, frame in enumerate(pred_frames[:k]):
        f = frame[["period", "series", "actual", "prediction", "fold"]].rename(columns={"prediction": f"pred_{i}"})
        merged = f if merged is None else merged.merge(f, on=["period", "series", "actual", "fold"], how="outer")
    pcols = [c for c in merged.columns if c.startswith("pred_")]
    merged["prediction"] = merged[pcols].mean(axis=1)
    merged["model"] = f"ensemble_top{k}"
    return merged[["period", "series", "actual", "prediction", "model", "fold"]]


def diagnostics(best_oof: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Break errors down by series, month, and volume bucket; save plots."""
    best_oof = best_oof.copy()
    best_oof["abs_pct_error"] = np.abs(best_oof["actual"] - best_oof["prediction"]) / best_oof["actual"].replace(0, np.nan) * 100
    best_oof["month"] = pd.to_datetime(best_oof["period"]).dt.month
    best_oof["volume_bucket"] = pd.qcut(best_oof["actual"], q=3, labels=["low", "medium", "high"], duplicates="drop")

    by_series = best_oof.groupby("series").apply(lambda g: pd.Series(sales_metrics(g["actual"], g["prediction"])), include_groups=False).reset_index()
    by_month = best_oof.groupby("month").apply(lambda g: pd.Series(sales_metrics(g["actual"], g["prediction"])), include_groups=False).reset_index()
    by_volume = best_oof.groupby("volume_bucket", observed=True).apply(lambda g: pd.Series(sales_metrics(g["actual"], g["prediction"])), include_groups=False).reset_index()

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    sample = best_oof[best_oof["series"] == best_oof["series"].iloc[0]].sort_values("period")
    axes[0].plot(sample["period"], sample["actual"], label="Actual", color="black")
    axes[0].plot(sample["period"], sample["prediction"], label="Predicted", color="steelblue", linestyle="--")
    axes[0].set_title(f"Actual vs Predicted — {sample['series'].iloc[0]}")
    axes[0].legend()
    resid = sample["actual"] - sample["prediction"]
    axes[1].bar(sample["period"], resid, color=np.where(resid >= 0, "#28A745", "#DC3545"))
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set_title("Residuals (actual − predicted)")
    fig.tight_layout()
    fig.savefig(out_dir / "forecast_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    by_series.to_csv(out_dir / "error_by_category.csv", index=False)
    by_month.to_csv(out_dir / "error_by_month.csv", index=False)
    by_volume.to_csv(out_dir / "error_by_volume.csv", index=False)
    return pd.concat([by_series.assign(breakdown="category"), by_month.assign(breakdown="month"), by_volume.assign(breakdown="volume")], ignore_index=True)


def shap_summary(model, X: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    import shap
    out_dir.mkdir(parents=True, exist_ok=True)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X[FEATURE_COLUMNS])
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(out_dir / "shap_feature_importance.csv", index=False)
    shap.summary_plot(shap_values, X[FEATURE_COLUMNS], show=False)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    return importance


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    # Prefer the enriched cleaned table (has synthetic Category/Stock_Level
    # columns). Rebuild it from raw only when missing or stale.
    cleaned_path = BASE_DIR / "data" / "processed" / "cleaned_data.csv"
    if cleaned_path.exists() and "Category" in pd.read_csv(cleaned_path, nrows=1).columns:
        cleaned_df = pd.read_csv(cleaned_path)
        print(f"Loaded enriched cleaned data: {cleaned_path} ({len(cleaned_df):,} rows)")
    else:
        if ENRICHED_PATH.exists():
            enriched_df = pd.read_pickle(ENRICHED_PATH)
        else:
            enriched_df = enrich(load_raw())
        cleaned_df = clean_data(enriched_df)
        save_processed(cleaned_df)
        print(f"Cleaned transactions: {len(cleaned_df):,}")

    featured = load_or_build_weekly(cleaned_df)
    print(f"Weekly series rows: {len(featured):,}; series: {featured['series'].nunique()}")

    # Baselines on the final holdout window.
    baseline_metrics, baseline_oof = baseline_predictions(featured, TEST_WEEKS)
    baseline_metrics.to_csv(REPORTS_DIR / "baseline_metrics.csv", index=False)

    # Prophet comparison.
    prophet_metrics, prophet_oof = evaluate_prophet(featured, TEST_WEEKS)
    prophet_oof.to_csv(REPORTS_DIR / "prophet_holdout_predictions.csv", index=False)

    # ML candidates via rolling-origin CV.
    ml_metrics, oof_by_model = evaluate_ml_candidates(featured, TEST_WEEKS)

    # Optuna tuning for the two best tree-based candidates.
    from forecasting import tune_tree_model, tuned_model_from_params
    tuned_params: dict[str, dict] = {}
    tuned_frames = []
    for base_name in ml_metrics.head(2)["model"].tolist():
        if base_name not in ("xgboost", "lightgbm", "random_forest"):
            continue
        params, best_wape = tune_tree_model(featured, base_name, n_trials=15, test_weeks=TEST_WEEKS)
        tuned_name = f"{base_name}_tuned"
        oof = rolling_origin_predictions(featured, tuned_name, tuned_model_from_params(base_name, params), test_weeks=TEST_WEEKS, n_splits=N_SPLITS)
        if oof.empty:
            continue
        pooled, _ = cv_metrics(oof)
        ml_metrics = pd.concat([ml_metrics, pd.DataFrame([{"model": tuned_name, "granularity": "weekly_category", **pooled.to_dict(orient="records")[0]}])], ignore_index=True)
        oof_by_model[tuned_name] = oof
        tuned_params[tuned_name] = params
        tuned_frames.append((tuned_name, params, best_wape))
        print(f"Tuned {tuned_name}: best trial WAPE={best_wape:.2f}")
    ml_metrics = ml_metrics.sort_values("wape").reset_index(drop=True)

    # Ensemble of top-3 ML models by WAPE.
    top3 = ml_metrics.head(3)["model"].tolist()
    ens = ensemble_predictions([oof_by_model[m] for m in top3])
    ens_pool, ens_folds = cv_metrics(ens)
    ens_metrics = pd.DataFrame([{"model": "ensemble_top3", "granularity": "weekly_category", **ens_pool.to_dict(orient="records")[0]}])
    ens.to_csv(REPORTS_DIR / "ensemble_oof_predictions.csv", index=False)

    comparison = pd.concat([baseline_metrics, prophet_metrics, ml_metrics, ens_metrics], ignore_index=True)
    comparison = comparison.sort_values("wape").reset_index(drop=True)
    comparison.to_csv(REPORTS_DIR / "forecast_model_comparison.csv", index=False)
    print(comparison.to_string(index=False))

    # Best model = lowest WAPE among non-baseline models; fall back to overall best.
    non_baseline = comparison[~comparison["model"].isin(["naive", "seasonal_naive", "moving_average_4", "moving_average_8"])]
    best_name = non_baseline.iloc[0]["model"]
    best_metrics = non_baseline.iloc[0].to_dict()

    # Diagnostics on the best model's out-of-fold predictions.
    best_oof = prophet_oof if best_name == "prophet" else (ens if best_name == "ensemble_top3" else oof_by_model[best_name])
    diag = diagnostics(best_oof, REPORTS_DIR)

    # SHAP on the best tree model (skip for prophet/ensemble).
    def estimator_for(name: str):
        if name in candidate_models():
            return candidate_models()[name]
        if name in tuned_params:
            return tuned_model_from_params(name.replace("_tuned", ""), tuned_params[name])
        return None

    shap_df = pd.DataFrame()
    shap_model_name = best_name if estimator_for(best_name) is not None else next(
        (m for m in ml_metrics["model"] if estimator_for(m) is not None), None
    )
    if shap_model_name is not None:
        largest_series = featured.groupby("series")[TARGET_COLUMN].sum().idxmax()
        series_frame = featured[featured["series"] == largest_series].sort_values("period")
        train = series_frame.iloc[:-TEST_WEEKS]
        model = clone(estimator_for(shap_model_name))
        model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])
        shap_df = shap_summary(model, train.tail(500), REPORTS_DIR)
        shap_df.insert(0, "model", shap_model_name)
        shap_df.insert(0, "series", largest_series)

    # Business framing: error in currency terms, compared on identical periods.
    total_actual = float(best_oof["actual"].sum())
    abs_error = float(np.abs(best_oof["actual"] - best_oof["prediction"]).sum())
    baseline_pred_col = baseline_metrics.iloc[0]["model"]
    baseline_joined = best_oof[["period", "series"]].merge(
        baseline_oof[["period", "series", "actual", baseline_pred_col]], on=["period", "series"], how="inner"
    )
    baseline_abs_error = float(np.abs(baseline_joined["actual"] - baseline_joined[baseline_pred_col]).sum())
    matched_keys = baseline_joined[["period", "series"]]
    best_matched = best_oof.merge(matched_keys, on=["period", "series"], how="inner")
    abs_error_matched = float(np.abs(best_matched["actual"] - best_matched["prediction"]).sum())
    matched_actual = float(best_matched["actual"].sum())
    business = {
        "best_model": best_name,
        "holdout_actual_revenue": matched_actual,
        "holdout_abs_error": abs_error_matched,
        "baseline_model": baseline_pred_col,
        "baseline_abs_error": baseline_abs_error,
        "error_reduction": baseline_abs_error - abs_error_matched,
        "error_reduction_pct": (baseline_abs_error - abs_error_matched) / baseline_abs_error * 100 if baseline_abs_error else np.nan,
    }
    pd.Series(business).to_csv(REPORTS_DIR / "business_impact.csv")

    # Train final models per series on ALL history and persist (matches CV protocol).
    usable = featured.copy()
    final_bundle = {"model_name": best_name, "metrics": best_metrics, "feature_columns": FEATURE_COLUMNS, "trained_rows": len(usable)}

    def fit_member(name: str, frame: pd.DataFrame):
        est = estimator_for(name)
        if est is None:
            return None
        est = clone(est)
        est.fit(frame[FEATURE_COLUMNS], frame[TARGET_COLUMN])
        return est

    if best_name == "ensemble_top3":
        final_bundle["ensemble_members"] = {
            series: {member: fit_member(member, group) for member in top3}
            for series, group in usable.groupby("series", sort=False)
        }
    elif estimator_for(best_name) is not None:
        final_bundle["estimators_by_series"] = {
            series: fit_member(best_name, group)
            for series, group in usable.groupby("series", sort=False)
        }
    elif best_name == "prophet":
        prophet_models = {}
        for series, group in usable.groupby("series", sort=False):
            train_all = prophet_frame(group.sort_values("period"))
            model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False,
                            holidays=prophet_holidays(train_all["ds"].dt.year.min(), train_all["ds"].dt.year.max()),
                            changepoint_prior_scale=0.05)
            model.fit(train_all)
            prophet_models[series] = model
        final_bundle["prophet_models"] = prophet_models
    # Calibrated prediction intervals: per-series 80th-percentile absolute OOF
    # residual as the half-width, targeting ~80% empirical coverage.
    oof_err = best_oof.assign(abs_err=lambda d: (d["actual"] - d["prediction"]).abs())
    final_bundle["interval_half_width_by_series"] = {
        series: float(group["abs_err"].quantile(0.8))
        for series, group in oof_err.groupby("series")
    }

    with (BASE_DIR / "models" / "best_forecast_model.pkl").open("wb") as fh:
        pickle.dump(final_bundle, fh)

    with mlflow.start_run(run_name="rigorous_demand_forecast"):
        mlflow.log_param("target", "weekly revenue by category")
        mlflow.log_param("test_weeks", TEST_WEEKS)
        mlflow.log_param("cleaned_transactions", len(cleaned_df))
        mlflow.log_param("best_model", best_name)
        for key, value in best_metrics.items():
            if isinstance(value, (int, float)) and not pd.isna(value):
                mlflow.log_metric(f"best_{key}", float(value))
        for artifact in [
            "forecast_model_comparison.csv",
            "error_by_category.csv",
            "shap_feature_importance.csv",
            "forecast_actual_vs_predicted.png",
            "business_impact.csv",
        ]:
            artifact_path = REPORTS_DIR / artifact
            if artifact_path.exists():
                mlflow.log_artifact(str(artifact_path))

    print("\n=== BEST MODEL ===")
    print(best_name, best_metrics)
    print("Business impact:", business)


if __name__ == "__main__":
    main()
