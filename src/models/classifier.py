"""XGBoost and Random Forest classifiers for job failure prediction."""

from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


def train_xgboost(X_train, y_train, params: dict) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=params.get("n_estimators", 300),
        max_depth=params.get("max_depth", 6),
        learning_rate=params.get("learning_rate", 0.1),
        subsample=params.get("subsample", 0.8),
        colsample_bytree=params.get("colsample_bytree", 0.8),
        eval_metric="logloss", random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train, params: dict) -> RandomForestClassifier:
    model = RandomForestClassifier(
        n_estimators=params.get("n_estimators", 300),
        max_depth=params.get("max_depth", 10),
        min_samples_split=params.get("min_samples_split", 5),
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def cross_validate(model, X, y, cv: int = 5) -> dict:
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")
    return {"mean_auc": scores.mean(), "std_auc": scores.std(), "scores": scores.tolist()}
