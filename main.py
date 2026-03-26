"""GPU Cluster Analytics — Pipeline Orchestrator.

Runs the full pipeline: data ingestion, feature engineering,
anomaly detection, clustering, and failure prediction.
"""

import argparse
import os

from src.models.train import load_config
from src.ingestion.load_data import get_spark_session, load_all_tables
from src.features.engineering import build_job_features, save_features
from src.features.transforms import handle_missing
from src.models.anomaly_detection import run_anomaly_detection, analyze_anomalies
from src.models.clustering import run_clustering_pipeline
from src.models.train import run_experiment
from src.evaluation.feature_importance import (
    compare_feature_importance, shap_analysis,
)


def main(config_path: str, skip_tuning: bool = False, phase: str = None): #type: ignore
    """Run the full analytics pipeline.

    Args:
        config_path: Path to config.yaml.
        skip_tuning: Skip Optuna HPO and use default params.
        phase: Run only a specific phase ("ingest", "anomaly", "cluster",
               "predict", "importance"). If None, run all.
    """
    config = load_config(config_path)
    os.makedirs(config["data"]["output_dir"], exist_ok=True)
    os.makedirs(config["plots"]["output_dir"], exist_ok=True)

    run_all = phase is None

    # ---- Step 1 & 2: Ingestion + Feature Engineering ----
    if run_all or phase == "ingest":
        print("\n" + "=" * 60)
        print("PHASE 1: Data Ingestion & Feature Engineering")
        print("=" * 60)

        spark = get_spark_session(config)
        tables = load_all_tables(spark, config)
        features_df = build_job_features(tables, config)
        save_features(features_df, config)
        spark.stop()
        print("Spark session stopped. Features saved.")

    if phase == "ingest":
        return

    # ---- Load features as pandas for ML phases ----
    import pandas as pd
    parquet_path = config["data"]["parquet"]
    print(f"\nLoading features from {parquet_path}...")
    df = pd.read_parquet(parquet_path)
    df = handle_missing(df, strategy="median")
    print(f"Loaded {len(df)} jobs, {len(df.columns)} columns")

    # ---- Phase 2a: Anomaly Detection ----
    if run_all or phase == "anomaly":
        print("\n" + "=" * 60)
        print("PHASE 2a: Anomaly Detection (Isolation Forest)")
        print("=" * 60)

        df, iso_model, iso_scaler = run_anomaly_detection(df, config)
        comparison = analyze_anomalies(df, config["features"]["anomaly"])
        print("\nAnomaly vs Normal feature comparison (top 5 by ratio):")
        print(comparison.head())

        # Save anomaly results
        anomaly_path = os.path.join(config["data"]["output_dir"], "anomaly_results.csv")
        df[["job_name", "is_anomaly", "anomaly_score"]].to_csv(anomaly_path, index=False)
        print(f"Anomaly results saved to {anomaly_path}")

    if phase == "anomaly":
        return

    # ---- Phase 2b: Clustering ----
    if run_all or phase == "cluster":
        print("\n" + "=" * 60)
        print("PHASE 2b: Workload Clustering (KMeans)")
        print("=" * 60)

        cluster_result = run_clustering_pipeline(df, config)
        df["cluster"] = cluster_result["labels"]

        # Save cluster assignments
        cluster_path = os.path.join(config["data"]["output_dir"], "cluster_results.csv")
        df[["job_name", "cluster"]].to_csv(cluster_path, index=False)
        print(f"Cluster results saved to {cluster_path}")

    if phase == "cluster":
        return

    # ---- Phase 3: Failure Prediction ----
    submission_features = config["features"]["submission"]
    results = None

    if run_all or phase == "predict":
        print("\n" + "=" * 60)
        print("PHASE 3: Early Failure Prediction")
        print("=" * 60)

        X = df[submission_features]
        y = df["is_failed"]

        print(f"Features: {len(submission_features)} submission-only")
        print(f"Target balance: {y.value_counts().to_dict()}")

        results = run_experiment(X, y, config, skip_tuning=skip_tuning) #type: ignore

    if phase == "predict":
        return

    # ---- Phase 4: Feature Importance ----
    if run_all or phase == "importance":
        print("\n" + "=" * 60)
        print("PHASE 4: Feature Importance Analysis")
        print("=" * 60)

        plot_dir = config["plots"]["output_dir"]
        dpi = config["plots"]["dpi"]

        if results is None:
            print("Skipping — prediction results not available. Run 'predict' phase first.")
            return

        X = df[submission_features]

        # Cross-model comparison
        models = {
            "XGBoost": results["xgboost"]["model"],
            "Random Forest": results["random_forest"]["model"],
        }
        compare_path = os.path.join(plot_dir, "feature_importance_comparison.png")
        compare_feature_importance(
            models, submission_features, top_n=19,
            save_path=compare_path, dpi=dpi,
        )
        print(f"Comparison plot saved to {compare_path}")

        # SHAP analysis for both models
        for name, key in [("xgboost", "xgboost"), ("rf", "random_forest")]:
            shap_path = os.path.join(plot_dir, f"{name}_shap_summary.png")
            shap_analysis(
                results[key]["model"], X, #type: ignore
                save_path=shap_path, dpi=dpi,
            )
            print(f"SHAP summary saved to {shap_path}")

    print("\n" + "=" * 60)
    print("Pipeline complete.")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU Cluster Analytics Pipeline")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--skip-tuning", action="store_true", help="Skip Optuna HPO")
    parser.add_argument("--phase", choices=["ingest", "anomaly", "cluster", "predict", "importance"],
                        default=None, help="Run only a specific phase")
    args = parser.parse_args()

    main(args.config, skip_tuning=args.skip_tuning, phase=args.phase)
