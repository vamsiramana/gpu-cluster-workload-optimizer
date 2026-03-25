"""XGBoost and Random Forest classifiers with Optuna hyperparameter tuning."""

import mlflow
import optuna
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score

# Suppress Optuna's verbose logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


def train_xgboost(X_train, y_train, params: dict) -> XGBClassifier:
    """Train an XGBoost classifier with given hyperparameters."""
    model = XGBClassifier(
        n_estimators=params.get("n_estimators", 300),
        max_depth=params.get("max_depth", 6),
        learning_rate=params.get("learning_rate", 0.1),
        subsample=params.get("subsample", 0.8),
        colsample_bytree=params.get("colsample_bytree", 0.8),
        min_child_weight=params.get("min_child_weight", 1),
        scale_pos_weight=params.get("scale_pos_weight", 1),
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, params: dict) -> RandomForestClassifier:
    """Train a Random Forest classifier with given hyperparameters."""
    model = RandomForestClassifier(
        n_estimators=params.get("n_estimators", 300),
        max_depth=params.get("max_depth", 10),
        min_samples_split=params.get("min_samples_split", 5),
        min_samples_leaf=params.get("min_samples_leaf", 1),
        class_weight=params.get("class_weight", "balanced"),
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def cross_validate(model, X, y, cv: int = 5) -> dict:
    """Cross-validate a model and return AUC-ROC statistics."""
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    return {
        "mean_auc": scores.mean(),
        "std_auc": scores.std(),
        "scores": scores.tolist(),
    }


def _create_xgboost_objective(X_train, y_train, config: dict):
    """Create an Optuna objective function for XGBoost tuning."""
    search_space = config["classification"]["xgboost"]["search_space"]
    cv_folds = config["evaluation"]["cv_folds"]

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators",
                search_space["n_estimators"][0],
                search_space["n_estimators"][1],
            ),
            "max_depth": trial.suggest_int(
                "max_depth", search_space["max_depth"][0], search_space["max_depth"][1]
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                search_space["learning_rate"][0],
                search_space["learning_rate"][1],
                log=True,
            ),
            "subsample": trial.suggest_float(
                "subsample", search_space["subsample"][0], search_space["subsample"][1]
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                search_space["colsample_bytree"][0],
                search_space["colsample_bytree"][1],
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight",
                search_space["min_child_weight"][0],
                search_space["min_child_weight"][1],
            ),
        }

        # Compute scale_pos_weight from class distribution
        n_pos = y_train.sum()
        n_neg = len(y_train) - n_pos
        params["scale_pos_weight"] = n_neg / max(n_pos, 1)

        model = XGBClassifier(
            **params,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_auc = scores.mean()
        cv_std = scores.std()

        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
            mlflow.log_params(params)
            mlflow.log_metric("cv_mean_auc", cv_auc)
            mlflow.log_metric("cv_std_auc", cv_std)

        return cv_auc

    return objective


def _create_rf_objective(X_train, y_train, config: dict):
    """Create an Optuna objective function for Random Forest tuning."""
    search_space = config["classification"]["random_forest"]["search_space"]
    cv_folds = config["evaluation"]["cv_folds"]

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators",
                search_space["n_estimators"][0],
                search_space["n_estimators"][1],
            ),
            "max_depth": trial.suggest_int(
                "max_depth", search_space["max_depth"][0], search_space["max_depth"][1]
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split",
                search_space["min_samples_split"][0],
                search_space["min_samples_split"][1],
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf",
                search_space["min_samples_leaf"][0],
                search_space["min_samples_leaf"][1],
            ),
        }

        params["class_weight"] = "balanced"

        model = RandomForestClassifier(
            **params,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_auc = scores.mean()
        cv_std = scores.std()

        with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
            mlflow.log_params(params)
            mlflow.log_metric("cv_mean_auc", cv_auc)
            mlflow.log_metric("cv_std_auc", cv_std)

        return cv_auc

    return objective


def tune_model(model_type: str, X_train, y_train, config: dict) -> dict:
    """Run Optuna hyperparameter search and return best parameters.

    Args:
        model_type: "xgboost" or "random_forest".
        X_train: Training features.
        y_train: Training labels.
        config: Parsed config.yaml dict.

    Returns:
        Dict of best hyperparameters.
    """
    n_trials = config["classification"]["n_trials"]

    if model_type == "xgboost":
        objective = _create_xgboost_objective(X_train, y_train, config)
    elif model_type == "random_forest":
        objective = _create_rf_objective(X_train, y_train, config)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = study.best_params
    print(f"  {model_type} best AUC: {study.best_value:.4f}")
    print(f"  Best params: {best}")

    return best
