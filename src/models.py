from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import (
    CLUSTER_FEATURES,
    CROP_FEATURES,
    CROP_TARGET,
    YIELD_FEATURES,
    YIELD_TARGET,
    preprocess_crop_recommendation,
    preprocess_crop_yield,
)
from .utils import ensure_dir, load_csv, project_root, save_json

ROOT = project_root()
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def resolve_data_path(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    names = ", ".join(path.name for path in candidates)
    raise FileNotFoundError(
        f"{label} not found. Expected one of: {names} in {DATA_DIR}"
    )


def load_yield_dataframe() -> pd.DataFrame:
    merged_candidates = [DATA_DIR / "crop_yield.csv", DATA_DIR / "Crop_yield.csv"]
    for path in merged_candidates:
        if path.exists():
            return load_csv(path)

    yield_candidates = [DATA_DIR / "yield_df.csv", DATA_DIR / "yield.csv"]
    yield_path = next((path for path in yield_candidates if path.exists()), None)

    rainfall_path = DATA_DIR / "rainfall.csv"
    temp_path = DATA_DIR / "temp.csv"
    pesticides_path = DATA_DIR / "pesticides.csv"

    missing = []
    if yield_path is None:
        missing.append("yield_df.csv or yield.csv")
    if not rainfall_path.exists():
        missing.append("rainfall.csv")
    if not temp_path.exists():
        missing.append("temp.csv")
    if not pesticides_path.exists():
        missing.append("pesticides.csv")

    if missing:
        missing_list = ", ".join(missing)
        raise FileNotFoundError(
            "Crop yield dataset not found. Provide crop_yield.csv or the component files: "
            f"{missing_list} in {DATA_DIR}"
        )

    yield_df = load_csv(yield_path)
    rainfall_df = load_csv(rainfall_path)
    temp_df = load_csv(temp_path)
    pesticides_df = load_csv(pesticides_path)

    required_yield = ["Area", "Year", "hg/ha_yield"]
    required_rain = ["Area", "Year", "average_rain_fall_mm_per_year"]
    required_temp = ["Area", "Year", "avg_temp"]

    missing_yield = [col for col in required_yield if col not in yield_df.columns]
    missing_rain = [col for col in required_rain if col not in rainfall_df.columns]
    missing_temp = [col for col in required_temp if col not in temp_df.columns]

    if missing_yield:
        missing_list = ", ".join(missing_yield)
        raise ValueError(f"yield dataset missing columns: {missing_list}")
    if missing_rain:
        missing_list = ", ".join(missing_rain)
        raise ValueError(f"rainfall dataset missing columns: {missing_list}")
    if missing_temp:
        missing_list = ", ".join(missing_temp)
        raise ValueError(f"temp dataset missing columns: {missing_list}")

    if "pesticides_tonnes" not in pesticides_df.columns:
        if "Value" in pesticides_df.columns:
            pesticides_df = pesticides_df.rename(columns={"Value": "pesticides_tonnes"})
        else:
            raise ValueError("pesticides dataset missing columns: pesticides_tonnes")

    if "Area" not in pesticides_df.columns or "Year" not in pesticides_df.columns:
        raise ValueError("pesticides dataset missing columns: Area, Year")

    pesticides_df = pesticides_df[["Area", "Year", "pesticides_tonnes"]]
    pesticides_df = (
        pesticides_df.groupby(["Area", "Year"], as_index=False)["pesticides_tonnes"]
        .mean()
    )

    merged = yield_df[required_yield].merge(
        rainfall_df[required_rain], on=["Area", "Year"], how="inner"
    )
    merged = merged.merge(temp_df[required_temp], on=["Area", "Year"], how="inner")
    merged = merged.merge(pesticides_df, on=["Area", "Year"], how="inner")
    return merged


def save_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    csv_path: Path,
    png_path: Path,
) -> None:
    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=True)
    importance_df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(importance_df["feature"], importance_df["importance"], color="#4C78A8")
    ax.set_xlabel("Importance")
    ax.set_title("Decision Tree Feature Importance")
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def save_cluster_scatter(
    features_scaled: np.ndarray,
    labels: np.ndarray,
    csv_path: Path,
    png_path: Path,
) -> None:
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(features_scaled)
    scatter_df = pd.DataFrame(
        {"pca1": coords[:, 0], "pca2": coords[:, 1], "cluster": labels}
    )
    scatter_df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(scatter_df["pca1"], scatter_df["pca2"], c=labels, cmap="tab10", s=16)
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.set_title("Soil Cluster Distribution (PCA)")
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def save_residual_plot(
    y_pred: np.ndarray,
    residuals: np.ndarray,
    csv_path: Path,
    png_path: Path,
) -> None:
    residual_df = pd.DataFrame({"y_pred": y_pred, "residual": residuals})
    residual_df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(y_pred, residuals, color="#F58518", s=16)
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1)
    ax.set_xlabel("Predicted Yield")
    ax.set_ylabel("Residual")
    ax.set_title("Residual Plot")
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def train_decision_tree_classifier(data_path: Path) -> dict:
    df = preprocess_crop_recommendation(load_csv(data_path))
    X = df[CROP_FEATURES]
    y = df[CROP_TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", DecisionTreeClassifier(random_state=42)),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(
            precision_score(y_test, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    model_path = MODELS_DIR / "decision_tree.joblib"
    joblib.dump(pipeline, model_path)

    importances = pipeline.named_steps["model"].feature_importances_
    save_feature_importance(
        CROP_FEATURES,
        importances,
        RESULTS_DIR / "feature_importance.csv",
        RESULTS_DIR / "feature_importance.png",
    )
    return metrics


def train_knn_clustering(data_path: Path, n_clusters: int = 4, n_neighbors: int = 10) -> dict:
    df = preprocess_crop_recommendation(load_csv(data_path))
    X = df[CLUSTER_FEATURES]

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(imputer.fit_transform(X))

    max_neighbors = max(2, min(n_neighbors, len(X_scaled) - 1))
    knn_graph = kneighbors_graph(X_scaled, n_neighbors=max_neighbors, include_self=False)

    clusterer = AgglomerativeClustering(
        n_clusters=n_clusters, linkage="ward", connectivity=knn_graph
    )
    labels = clusterer.fit_predict(X_scaled)

    silhouette = silhouette_score(X_scaled, labels)

    cluster_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=min(5, len(X_scaled) - 1))),
        ]
    )
    cluster_pipeline.fit(X, labels)

    model_path = MODELS_DIR / "knn_cluster_assigner.joblib"
    joblib.dump(cluster_pipeline, model_path)

    save_cluster_scatter(
        X_scaled,
        labels,
        RESULTS_DIR / "cluster_scatter.csv",
        RESULTS_DIR / "cluster_scatter.png",
    )

    return {
        "silhouette_score": float(silhouette),
        "n_samples": int(len(X_scaled)),
        "n_clusters": int(n_clusters),
        "n_neighbors": int(max_neighbors),
    }


def train_linear_regression() -> dict:
    df = preprocess_crop_yield(load_yield_dataframe())
    X = df[YIELD_FEATURES]
    y = df[YIELD_TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    r2 = float(r2_score(y_test, y_pred))

    model_path = MODELS_DIR / "linear_regression.joblib"
    joblib.dump(pipeline, model_path)

    residuals = y_test.to_numpy() - y_pred
    save_residual_plot(
        y_pred,
        residuals,
        RESULTS_DIR / "residuals.csv",
        RESULTS_DIR / "residuals.png",
    )

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }


def train_all() -> None:
    ensure_dir(MODELS_DIR)
    ensure_dir(RESULTS_DIR)

    metrics: dict[str, dict] = {}

    crop_path = resolve_data_path(
        [DATA_DIR / "crop_recommendation.csv", DATA_DIR / "Crop_recommendation.csv"],
        "Crop recommendation dataset",
    )

    metrics["classification"] = train_decision_tree_classifier(crop_path)
    metrics["clustering"] = train_knn_clustering(crop_path)
    metrics["regression"] = train_linear_regression()

    save_json(RESULTS_DIR / "metrics.json", metrics)
    save_json(
        RESULTS_DIR / "metadata.json",
        {
            "crop_features": CROP_FEATURES,
            "cluster_features": CLUSTER_FEATURES,
            "yield_features": YIELD_FEATURES,
        },
    )


if __name__ == "__main__":
    train_all()
