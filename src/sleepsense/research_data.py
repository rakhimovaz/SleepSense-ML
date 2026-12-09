"""Read-only access to the exported research results (data/research/*.csv).

Each loader checks that the expected columns exist, so a wrong or partial
export produces a clear MissingResearchFile message instead of a broken chart.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import config
from .schema import original_feature, pretty_feature

MODEL_ORDER = ["Baseline", "Logistic Regression", "Random Forest", "XGBoost"]

EXPECTED_COLUMNS: dict[str, list[str]] = {
    "model_comparison.csv": ["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Average Precision"],
    "cross_validation.csv": ["Model", "Precision", "Recall", "F1-score", "ROC-AUC", "ROC-AUC Std", "Average Precision"],
    "cross_validation_folds.csv": ["Model", "Fold", "precision", "recall", "f1", "roc_auc", "average_precision"],
    "diagnostic_experiment.csv": ["Class Weight", "Precision", "Recall", "F1-score", "ROC-AUC", "Average Precision"],
    "shap_importance.csv": ["Feature", "Importance"],
    "confusion_matrices.csv": ["Model", "TN", "FP", "FN", "TP", "Source"],
    "feature_selection.csv": ["Variant", "Precision", "Recall", "F1", "ROC-AUC", "ROC-AUC Std", "AP"],
    "preprocessing_comparison.csv": ["Variant", "Precision", "Recall", "F1", "ROC-AUC", "ROC-AUC Std", "AP"],
    "bootstrap_ci.csv": ["Metric", "Bootstrap Mean", "95% CI Lower", "95% CI Upper"],
    "dataset_summary.csv": ["Item", "Value", "Source"],
}


class MissingResearchFile(FileNotFoundError):
    pass


@lru_cache(maxsize=None)
def load(name: str, directory: Path = config.RESEARCH_DIR) -> pd.DataFrame:
    path = directory / name
    if not path.exists():
        raise MissingResearchFile(f"Research file missing: data/research/{name}")
    df = pd.read_csv(path)
    missing = [c for c in EXPECTED_COLUMNS.get(name, []) if c not in df.columns]
    if missing:
        raise MissingResearchFile(f"data/research/{name} is missing columns: {missing}")
    return df


def dataset_summary() -> dict[str, str]:
    df = load("dataset_summary.csv")
    return dict(zip(df["Item"], df["Value"].astype(str)))


def confusion(model: str) -> pd.DataFrame:
    row = load("confusion_matrices.csv").set_index("Model").loc[model]
    return pd.DataFrame(
        [[row.TN, row.FP], [row.FN, row.TP]],
        index=["Actual: NRS absent", "Actual: NRS present"],
        columns=["Predicted: absent", "Predicted: present"],
    )


def shap_importance() -> pd.DataFrame:
    df = load("shap_importance.csv").copy()
    df["label"] = df["Feature"].map(pretty_feature)
    df["original"] = df["Feature"].map(original_feature)
    return df.sort_values("Importance", ascending=False).reset_index(drop=True)


def shap_grouped() -> pd.DataFrame:
    """Sum of mean |SHAP| of the one-hot columns of each original feature.

    Note: Σ_j mean|φ_j| is an UPPER BOUND of mean|Σ_j φ_j|; per-sample SHAP
    values were not exported, so the exact grouped value cannot be computed.
    """
    df = shap_importance()
    out = df.groupby("original", as_index=False)["Importance"].sum()
    return out.sort_values("Importance", ascending=False).reset_index(drop=True)
