"""K-Means clustering and Isolation Forest anomaly detection."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score


def find_optimal_k(X: np.ndarray, k_range: list[int], random_state: int = 42) -> dict:
    results = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        score = silhouette_score(X, labels)
        results[k] = {"model": km, "labels": labels, "silhouette": score}
        print(f"k={k}: silhouette={score:.4f}")
    return results


def run_kmeans(X: np.ndarray, n_clusters: int, random_state: int = 42):
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    return labels, km


def detect_anomalies(X: np.ndarray, contamination: float = 0.05,
                     n_estimators: int = 200, random_state: int = 42):
    iso = IsolationForest(contamination=contamination, n_estimators=n_estimators,
                          random_state=random_state)
    preds = iso.fit_predict(X)
    n_anom = (preds == -1).sum()
    print(f"Detected {n_anom} anomalies ({n_anom/len(X)*100:.1f}%)")
    return preds, iso
