from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import shap
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from data_prep import build_rfm, clean_data, load_data


mlflow.set_experiment("NeuralRetail")


def load_churn_dataset() -> pd.DataFrame:
    """Load the cleaned data and build the customer-level RFM dataframe."""

    raw_df = load_data()
    cleaned_df = clean_data(raw_df)
    rfm_df = build_rfm(cleaned_df)

    # Define churn from recency: customers who have not purchased in more than 90 days are treated as churned.
    rfm_df["Churn"] = (rfm_df["Recency"] > 90).astype(int)

    return rfm_df


def train_churn_model(rfm_df: pd.DataFrame):
    """Split the data, train XGBoost, and evaluate the classifier."""

    feature_columns = ["Recency", "Frequency", "Monetary"]
    X = rfm_df[feature_columns]
    y = rfm_df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        eval_metric="logloss",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # AUC-ROC measures how well the model separates churned and non-churned customers across all classification thresholds.
    # A score near 1.0 means the model ranks churned customers ahead of non-churned customers very well.
    auc_roc = roc_auc_score(y_test, y_proba)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    metrics = {
        "AUC-ROC": auc_roc,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }

    return model, X_train, X_test, y_test, metrics


def save_shap_summary(model: XGBClassifier, X_train: pd.DataFrame, X_test: pd.DataFrame, output_path: str = "reports/shap_summary.png") -> None:
    """Create and save a SHAP summary plot for the churn model."""

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Train and save the churn model."""

    with mlflow.start_run(run_name="churn_classification"):
        raw_df = load_data("data/raw/online_retail_II.xlsx")
        rfm_df = load_churn_dataset() if Path("data/processed/customer_rfm.csv").exists() else build_rfm(clean_data(raw_df))
        model, X_train, X_test, y_test, metrics = train_churn_model(rfm_df)

        model_path = Path("models/churn_model.pkl")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with model_path.open("wb") as model_file:
            pickle.dump(model, model_file)

        save_shap_summary(model, X_train, X_test, output_path="reports/shap_summary.png")

        mlflow.log_params(
            {
                "model_type": "XGBoostClassifier",
                "test_size": 0.2,
                "random_state": 42,
                "recency_churn_threshold_days": 90,
                "n_estimators": 200,
                "learning_rate": 0.05,
                "max_depth": 4,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
            }
        )
        mlflow.log_metrics(
            {
                "auc_roc": metrics["AUC-ROC"],
                "f1": metrics["F1"],
                "precision": metrics["Precision"],
                "recall": metrics["Recall"],
            }
        )
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact("reports/shap_summary.png")

        print(f"Saved churn model to {model_path}")
        print("Churn metrics:")
        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value:.4f}")
        print("Saved SHAP summary plot to reports/shap_summary.png")


if __name__ == "__main__":
    main()
