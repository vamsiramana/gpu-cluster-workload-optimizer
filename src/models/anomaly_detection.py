"""Isolation Forest anomaly detection for compute bottleneck identification."""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from src.features.transforms import handle_missing, scale_features


def run_anomaly_detection(
    df: pd.DataFrame, config: dict
) -> tuple[pd.DataFrame, IsolationForest, object]:
    """Run Isolation Forest on runtime anomaly features.

    Args:
        df: Feature DataFrame (one row per job).
        config: Parsed config.yaml dict.

    Returns:
        Tuple of (augmented DataFrame with is_anomaly column,
                  fitted IsolationForest model,
                  fitted StandardScaler).
    """
    anomaly_features = config["features"]["anomaly"]
    if_config = config["clustering"]["isolation_forest"]

    # Missing values
    X = handle_missing(df, strategy=if_config["missing_strategy"])[anomaly_features]

    # Scale features
    X_scaled_df, scaler = scale_features(X, anomaly_features)  # type: ignore
    X_scaled = X_scaled_df.values

    # Fit Isolation Forest
    iso = IsolationForest(
        contamination=if_config["contamination"],
        n_estimators=if_config["n_estimators"],
        random_state=if_config["random_state"],
    )
    preds = iso.fit_predict(X_scaled)

    # IsolationForest returns 1=normal, -1=anomaly
    df = df.copy()
    df["is_anomaly"] = (preds == -1).astype(int)
    df["anomaly_score"] = iso.decision_function(X_scaled)

    n_anomaly = df["is_anomaly"].sum()
    n_total = len(df)
    print(
        f"Anomaly detection: {n_anomaly} anomalies "
        f"({100 * n_anomaly / n_total:.1f}%) out of {n_total} jobs"
    )

    return df, iso, scaler


def analyze_anomalies(df: pd.DataFrame, anomaly_features: list[str]) -> pd.DataFrame:
    """Compare feature statistics between anomalous and normal jobs.

    Returns a DataFrame with mean and median values for each feature,
    split by anomaly status.
    """
    normal = df[df["is_anomaly"] == 0][anomaly_features]
    anomalous = df[df["is_anomaly"] == 1][anomaly_features]

    comparison = pd.DataFrame(
        {
            "normal_mean": normal.mean(),
            "anomaly_mean": anomalous.mean(),
            "normal_median": normal.median(),
            "anomaly_median": anomalous.median(),
        }
    )
    comparison["ratio_mean"] = comparison["anomaly_mean"] / comparison[
        "normal_mean"
    ].replace(0, np.nan)
    comparison = comparison.sort_values("ratio_mean", ascending=False)

    return comparison


def sweep_contamination(df: pd.DataFrame, config: dict) -> dict:
    """Run Isolation Forest with multiple contamination values for comparison.

    Args:
        df: Feature DataFrame.
        config: Parsed config.yaml dict. Reads sweep values from
                config["clustering"]["isolation_forest"]["contamination_sweep"].

    Returns:
        Dict mapping contamination value to (n_anomalies, anomaly_percentage, model).
    """
    values = config["clustering"]["isolation_forest"]["contamination_sweep"]

    anomaly_features = config["features"]["anomaly"]
    if_config = config["clustering"]["isolation_forest"]

    X = handle_missing(df, strategy=if_config["missing_strategy"])[anomaly_features]
    X_scaled_df, _ = scale_features(X, anomaly_features)  # type: ignore
    X_scaled = X_scaled_df.values

    results = {}
    for c in values:
        iso = IsolationForest(
            contamination=c,
            n_estimators=if_config["n_estimators"],
            random_state=if_config["random_state"],
        )
        preds = iso.fit_predict(X_scaled)
        n_anom = (preds == -1).sum()
        pct = 100 * n_anom / len(X_scaled)
        results[c] = {"n_anomalies": n_anom, "pct": pct, "model": iso}
        print(f"  contamination={c:.2f}: {n_anom} anomalies ({pct:.1f}%)")

    return results
