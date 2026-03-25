"""Feature importance analysis using built-in importance and SHAP."""

import pandas as pd
import matplotlib.pyplot as plt
import shap


def get_builtin_importance(model, feature_names: list[str]) -> pd.DataFrame:
    """Extract tree-based feature importances as a sorted DataFrame."""
    return pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)


def plot_feature_importance(
    importance_df: pd.DataFrame, top_n: int = 19,
    save_path: str = None, dpi: int = 150,
):
    """Plot horizontal bar chart of top feature importances."""
    top = importance_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["feature"][::-1], top["importance"][::-1])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi)
    plt.close(fig)
    return fig


def compare_feature_importance(
    models: dict, feature_names: list[str],
    top_n: int = 19, save_path: str = None, dpi: int = 150,
):
    """Side-by-side feature importance comparison across models.

    Args:
        models: Dict mapping model name to fitted model (e.g. {"XGBoost": xgb, "RF": rf}).
        feature_names: List of feature names.
        top_n: Number of top features to show.
        save_path: Optional path to save the figure.
        dpi: Plot resolution.
    """
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(8 * n_models, 6))
    if n_models == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, models.items()):
        imp_df = get_builtin_importance(model, feature_names)
        top = imp_df.head(top_n)
        ax.barh(top["feature"][::-1], top["importance"][::-1])
        ax.set_xlabel("Importance")
        ax.set_title(f"{name}")

    plt.suptitle(f"Top {top_n} Feature Importances — Model Comparison", fontsize=14)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi)
    plt.close(fig)
    return fig


def shap_analysis(model, X: pd.DataFrame, save_path: str = None, dpi: int = 150):
    """Compute SHAP values and generate a summary plot."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap.summary_plot(shap_values, X, show=False)
    if save_path:
        plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    return shap_values
