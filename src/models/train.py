"""MLflow experiment tracking and training orchestration."""

import os
import yaml
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
from sklearn.model_selection import train_test_split

from src.models.classifier import (
    train_xgboost, train_random_forest, cross_validate, tune_model,
)
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.feature_importance import (
    get_builtin_importance, plot_feature_importance,
)


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_experiment(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
    skip_tuning: bool = False,
) -> dict:
    """Train XGBoost and Random Forest with Optuna HPO on submission features.

    Args:
        X: Submission feature DataFrame.
        y: Binary target (is_failed).
        config: Parsed config.yaml dict.
        skip_tuning: If True, use default params instead of Optuna search.

    Returns:
        Dict with trained models, metrics, and best params for each model.
    """
    eval_config = config["evaluation"]
    plot_dir = config["plots"]["output_dir"]
    dpi = config["plots"]["dpi"]
    os.makedirs(plot_dir, exist_ok=True)

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=eval_config["test_size"],
        random_state=eval_config["random_state"],
        stratify=y,
    )

    feature_names = X.columns.tolist()
    results = {}

    # --- XGBoost ---
    print("\n=== XGBoost (submission features) ===")
    with mlflow.start_run(run_name="xgboost_submission"):
        if skip_tuning:
            xgb_params = {
                "n_estimators": 300, "max_depth": 6, "learning_rate": 0.1,
                "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1,
            }
        else:
            print("Tuning hyperparameters...")
            xgb_params = tune_model("xgboost", X_train, y_train, config)

        # Add scale_pos_weight
        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos
        xgb_params["scale_pos_weight"] = n_neg / max(n_pos, 1)

        model = train_xgboost(X_train, y_train, xgb_params)
        metrics = compute_classification_metrics(model, X_test, y_test)
        cv = cross_validate(model, X, y, eval_config["cv_folds"])

        mlflow.log_params(xgb_params)
        mlflow.log_metrics(metrics)
        mlflow.log_metric("cv_mean_auc", cv["mean_auc"])
        mlflow.log_metric("cv_std_auc", cv["std_auc"])
        mlflow.xgboost.log_model(model, "model") #type: ignore

        # Feature importance plot
        imp_df = get_builtin_importance(model, feature_names)
        save_path = os.path.join(plot_dir, "xgboost_feature_importance.png")
        plot_feature_importance(imp_df, top_n=19, save_path=save_path, dpi=dpi)
        mlflow.log_artifact(save_path)

        print(f"XGBoost — AUC: {metrics.get('auc_roc', 'N/A'):.4f}, "
              f"F1: {metrics['f1']:.4f}, CV AUC: {cv['mean_auc']:.4f}")

    results["xgboost"] = {
        "model": model, "params": xgb_params,
        "metrics": metrics, "cv": cv, "importance": imp_df,
    }

    # --- Random Forest ---
    print("\n=== Random Forest (submission features) ===")
    with mlflow.start_run(run_name="rf_submission"):
        if skip_tuning:
            rf_params = {
                "n_estimators": 300, "max_depth": 15,
                "min_samples_split": 5, "min_samples_leaf": 2,
            }
        else:
            print("Tuning hyperparameters...")
            rf_params = tune_model("random_forest", X_train, y_train, config)

        rf_params["class_weight"] = "balanced" #type: ignore

        model = train_random_forest(X_train, y_train, rf_params)
        metrics = compute_classification_metrics(model, X_test, y_test)
        cv = cross_validate(model, X, y, eval_config["cv_folds"])

        mlflow.log_params({k: v for k, v in rf_params.items() if k != "class_weight"})
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_metrics(metrics)
        mlflow.log_metric("cv_mean_auc", cv["mean_auc"])
        mlflow.log_metric("cv_std_auc", cv["std_auc"])
        mlflow.sklearn.log_model(model, "model") #type: ignore

        imp_df = get_builtin_importance(model, feature_names)
        save_path = os.path.join(plot_dir, "rf_feature_importance.png")
        plot_feature_importance(imp_df, top_n=19, save_path=save_path, dpi=dpi)
        mlflow.log_artifact(save_path)

        print(f"RF — AUC: {metrics.get('auc_roc', 'N/A'):.4f}, "
              f"F1: {metrics['f1']:.4f}, CV AUC: {cv['mean_auc']:.4f}")

    results["random_forest"] = {
        "model": model, "params": rf_params,
        "metrics": metrics, "cv": cv, "importance": imp_df,
    }

    return results
