"""MLflow experiment tracking and training orchestration."""

import yaml
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
from sklearn.model_selection import train_test_split
from src.models.classifier import train_xgboost, train_random_forest, cross_validate
from src.evaluation.metrics import compute_classification_metrics


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_experiment(X: pd.DataFrame, y: pd.Series, config: dict):
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["evaluation"]["test_size"],
        random_state=config["evaluation"]["random_state"], stratify=y,
    )

    with mlflow.start_run(run_name="xgboost"):
        params = config["classification"]["xgboost"]
        mlflow.log_params(params)
        model = train_xgboost(X_train, y_train, params)
        metrics = compute_classification_metrics(model, X_test, y_test)
        mlflow.log_metrics(metrics)
        mlflow.xgboost.log_model(model, "model")
        cv = cross_validate(model, X, y, config["evaluation"]["cv_folds"])
        mlflow.log_metric("cv_mean_auc", cv["mean_auc"])
        print(f"XGBoost — AUC: {metrics['auc_roc']:.4f}, CV: {cv['mean_auc']:.4f}")

    with mlflow.start_run(run_name="random_forest"):
        params = config["classification"]["random_forest"]
        mlflow.log_params(params)
        model = train_random_forest(X_train, y_train, params)
        metrics = compute_classification_metrics(model, X_test, y_test)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")
        cv = cross_validate(model, X, y, config["evaluation"]["cv_folds"])
        mlflow.log_metric("cv_mean_auc", cv["mean_auc"])
        print(f"RF — AUC: {metrics['auc_roc']:.4f}, CV: {cv['mean_auc']:.4f}")


if __name__ == "__main__":
    config = load_config()
    print("Load processed data and run: run_experiment(X, y, config)")
