"""KMeans clustering for workload segmentation by resource profile."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from src.features.transforms import log_transform, scale_features, handle_missing


def find_optimal_k(
    X: np.ndarray,
    k_range: list[int],
    n_init: int = 20,
    max_iter: int = 500,
    random_state: int = 42,
    sample_size: int = None, #type: ignore
) -> dict:
    """Test multiple k values and report silhouette scores.

    Args:
        X: Scaled feature matrix.
        k_range: List of k values to test.
        n_init: Number of KMeans initializations per k.
        max_iter: Maximum iterations per KMeans run.
        random_state: Random seed.
        sample_size: Subsample size for silhouette computation (None=use all).

    Returns:
        Dict mapping k to {model, labels, silhouette, inertia}.
    """
    results = {}
    for k in k_range:
        labels, km = run_kmeans(
            X=X,
            n_clusters=k,
            n_init=n_init,
            max_iter=max_iter,
            random_state=random_state,
        )

        # Subsample for silhouette if dataset is large
        if sample_size and len(X) > sample_size:
            idx = np.random.choice(len(X), sample_size, replace=False)
            score = silhouette_score(X[idx], labels[idx])
        else:
            score = silhouette_score(X, labels)

        results[k] = {
            "model": km,
            "labels": labels,
            "silhouette": score,
            "inertia": km.inertia_,
        }
        print(f"  k={k}: silhouette={score:.4f}, inertia={km.inertia_:.0f}")

    return results


def run_kmeans(
    X: np.ndarray,
    n_clusters: int,
    n_init: int = 20,
    max_iter: int = 500,
    random_state: int = 42,
):
    """Train KMeans with specified number of clusters."""
    km = KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        max_iter=max_iter,
        random_state=random_state,
    )
    labels = km.fit_predict(X)
    return labels, km


def run_clustering_pipeline(df: pd.DataFrame, config: dict) -> dict:
    """End-to-end clustering: feature selection, transforms, optimal k search.

    Args:
        df: Feature DataFrame (one row per job).
        config: Parsed config.yaml dict.

    Returns:
        Dict with keys: labels, best_k, best_model, scaler, metrics, all_results.
    """
    clust_config = config["clustering"]["kmeans"]
    eval_config = config["evaluation"]
    feat_config = config["features"]["clustering"]

    columns = feat_config["columns"]
    log_cols = feat_config.get("log_transform", [])

    # Select and prepare features
    X_df = df[columns].copy()
    X_df = handle_missing(X_df) #type: ignore

    # Log transform skewed features
    if log_cols:
        X_df = log_transform(X_df, log_cols)

    # StandardScaler
    X_scaled_df, scaler = scale_features(X_df, columns)
    X_scaled = X_scaled_df.values

    # Find optimal k
    print("Searching for optimal k...")
    results = find_optimal_k(
        X_scaled,
        k_range=clust_config["k_range"],
        n_init=clust_config["n_init"],
        max_iter=clust_config["max_iter"],
        random_state=clust_config["random_state"],
        sample_size=eval_config.get("sample_size_silhouette"),
    )

    # Select best k by silhouette score
    best_k = max(results, key=lambda k: results[k]["silhouette"])
    best = results[best_k]
    print(f"Best k={best_k} (silhouette={best['silhouette']:.4f})")

    return {
        "labels": best["labels"],
        "best_k": best_k,
        "best_model": best["model"],
        "scaler": scaler,
        "metrics": {
            k: {"silhouette": r["silhouette"], "inertia": r["inertia"]}
            for k, r in results.items()
        },
        "all_results": results,
    }
