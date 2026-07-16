from pathlib import Path
import pickle

import mlflow
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from data_prep import build_rfm, clean_data, load_data


mlflow.set_experiment("NeuralRetail")


def choose_best_k(rfm_df: pd.DataFrame, k_values=range(6, 11)):
    """Pick the best KMeans cluster count using silhouette score."""

    feature_columns = ["Recency", "Frequency", "Monetary"]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(rfm_df[feature_columns])

    best_k = None
    best_score = -1
    best_model = None

    for k in k_values:
        # Silhouette score measures how well-separated the clusters are; higher values mean points fit their own cluster better than neighboring clusters.
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = model.fit_predict(scaled_features)
        score = silhouette_score(scaled_features, cluster_labels)
        print(f"k={k}, silhouette_score={score:.4f}")

        if score > best_score:
            best_score = score
            best_k = k
            best_model = model

    print(f"Selected best k={best_k} with silhouette_score={best_score:.4f}")
    return best_k, best_score, best_model, scaler


def label_clusters(rfm_df: pd.DataFrame, model: KMeans) -> pd.DataFrame:
    """Label clusters using simple centroid ranking logic."""

    labeled_df = rfm_df.copy()
    labeled_df["Cluster"] = model.labels_

    centroid_summary = (
        labeled_df.groupby("Cluster")[["Recency", "Frequency", "Monetary"]]
        .mean()
        .reset_index()
    )

    # Rank clusters by the customer value pattern in their centroids so the labels reflect the averages in each group.
    centroid_summary["vip_rank"] = (
        centroid_summary["Recency"].rank(ascending=True)
        + centroid_summary["Frequency"].rank(ascending=False)
        + centroid_summary["Monetary"].rank(ascending=False)
    )
    centroid_summary["new_rank"] = (
        centroid_summary["Recency"].rank(ascending=True)
        + centroid_summary["Frequency"].rank(ascending=True)
        + centroid_summary["Monetary"].rank(ascending=True)
    )
    centroid_summary["at_risk_rank"] = (
        centroid_summary["Recency"].rank(ascending=False)
        + centroid_summary["Frequency"].rank(ascending=True)
        + centroid_summary["Monetary"].rank(ascending=True)
    )

    vip_cluster = int(centroid_summary.sort_values("vip_rank").iloc[0]["Cluster"])
    new_cluster = int(centroid_summary.sort_values("new_rank").iloc[0]["Cluster"])
    at_risk_cluster = int(centroid_summary.sort_values("at_risk_rank").iloc[0]["Cluster"])

    cluster_to_label = {cluster: "Regular" for cluster in centroid_summary["Cluster"]}
    cluster_to_label[vip_cluster] = "VIP"
    cluster_to_label[new_cluster] = "New"
    cluster_to_label[at_risk_cluster] = "At-Risk"

    labeled_df["Segment"] = labeled_df["Cluster"].map(cluster_to_label)

    return labeled_df, centroid_summary, cluster_to_label


def main() -> None:
    """Load data, build customer segments, and save the outputs."""

    with mlflow.start_run(run_name="customer_segmentation"):
        # Load and clean the retail data before building the customer-level RFM table.
        raw_df = load_data("data/raw/online_retail_II.xlsx")
        cleaned_df = clean_data(raw_df)
        rfm_df = build_rfm(cleaned_df)
        rfm_path = Path("data/processed/customer_rfm.csv")
        rfm_path.parent.mkdir(parents=True, exist_ok=True)
        rfm_df.to_csv(rfm_path, index=False)

        # Scale the RFM features so KMeans treats recency, frequency, and monetary value on the same scale.
        best_k, best_score, model, scaler = choose_best_k(rfm_df)

        feature_columns = ["Recency", "Frequency", "Monetary"]
        scaled_features = scaler.fit_transform(rfm_df[feature_columns])

        # Fit the final model using the selected cluster count so we can assign a segment to each customer.
        final_model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        final_model.fit(scaled_features)

        labeled_df, centroid_summary, cluster_to_label = label_clusters(rfm_df, final_model)

        model_path = Path("models/kmeans_model.pkl")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with model_path.open("wb") as model_file:
            pickle.dump({"model": final_model, "scaler": scaler, "best_k": best_k, "silhouette_score": best_score}, model_file)

        output_path = Path("data/processed/customer_segments.csv")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        labeled_df.to_csv(output_path, index=False)

        mlflow.log_params(
            {
                "model_type": "KMeans",
                "k_min": 6,
                "k_max": 10,
                "selected_k": best_k,
                "random_state": 42,
                "n_init": 10,
            }
        )
        mlflow.log_metrics(
            {
                "silhouette_score": best_score,
            }
        )
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(output_path))

        print(f"Saved model to {model_path}")
        print(f"Saved labeled customer segments to {output_path}")
        print("Cluster label mapping:", cluster_to_label)
        print("Centroid summary:")
        print(centroid_summary)


if __name__ == "__main__":
    main()
