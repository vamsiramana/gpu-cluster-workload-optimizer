"""Feature importance analysis using built-in importance and SHAP."""

import pandas as pd
import matplotlib.pyplot as plt


def get_builtin_importance(model, feature_names: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 15, save_path: str = None):
    top = importance_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["feature"][::-1], top["importance"][::-1])
    ax.set_xlabel("Importance")
    ax.set_title(f"Top {top_n} Feature Importances")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def shap_analysis(model, X: pd.DataFrame, save_path: str = None):
    try:
        import shap
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        shap.summary_plot(shap_values, X, show=False)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        return shap_values
    except ImportError:
        print("SHAP not installed. Run: pip install shap")
        return None
