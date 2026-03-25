"""Evaluation metrics for classification and clustering."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    silhouette_score,
)


def compute_classification_metrics(model, X_test, y_test) -> dict:
    """Compute classification metrics including confusion matrix stats."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }
    if y_proba is not None:
        metrics["auc_roc"] = roc_auc_score(y_test, y_proba)
    return metrics


def compute_clustering_metrics(
    X: np.ndarray, labels: np.ndarray, sample_size: int = None,
    random_state: int = 42,
) -> dict:
    """Compute clustering quality metrics with optional silhouette subsampling."""
    if sample_size and len(X) > sample_size:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(len(X), sample_size, replace=False)
        sil = silhouette_score(X[idx], labels[idx])
    else:
        sil = silhouette_score(X, labels)

    return {
        "silhouette": sil,
    }
