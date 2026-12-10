"""Read-only access to the exported research results (data/research/*.csv).

All CSV files except dataset_summary.csv are copied unchanged from the team's
final ML package (SleepSense_FINAL_ML_Package.zip, notebook
SleepSense_ML_Experiments-4.ipynb). Each loader checks that the expected
columns exist, so a wrong or partial export produces a clear
MissingResearchFile message instead of a broken chart.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import config
from .schema import original_feature, pretty_feature

MODEL_ORDER = ["Baseline", "Logistic Regression", "Random Forest", "XGBoost"]

# The final package names the majority-class model "Majority Baseline" in some files
# and "Baseline" in others. The app shows one name everywhere; the files stay verbatim.
_MODEL_ALIASES = {"Majority Baseline": "Baseline"}

FIGURES_DIR = config.RESEARCH_DIR / "figures"

EXPECTED_COLUMNS: dict[str, list[str]] = {
    "model_comparison.csv": ["Model", "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Average Precision"],
    "final_model_metrics.csv": ["Model", "Accuracy", "Balanced Accuracy", "Precision", "Recall", "Specificity",
                                "F1-score", "ROC-AUC", "Average Precision"],
    "cross_validation.csv": ["Model", "Precision", "Recall", "F1-score", "ROC-AUC", "ROC-AUC Std", "Average Precision"],
    "cross_validation_folds.csv": ["Model", "Fold", "precision", "recall", "f1", "roc_auc", "average_precision"],
    "diagnostic_experiment.csv": ["Class Weight", "Precision", "Recall", "F1-score", "ROC-AUC", "Average Precision"],
    "smote_comparison.csv": ["Model", "Precision", "Precision Std", "Recall", "Recall Std", "F1-score", "F1-score Std",
                             "ROC-AUC", "ROC-AUC Std", "Average Precision", "Average Precision Std"],
    "threshold_optimization.csv": ["Threshold", "Precision", "Recall", "Specificity", "F1-score"],
    "gender_subgroup_analysis.csv": ["Gender Code", "Samples", "Positive Cases", "Prevalence", "Accuracy", "Precision",
                                     "Recall", "Specificity", "F1-score", "ROC-AUC", "Average Precision"],
    "bootstrap_confidence_intervals.csv": ["Metric", "Bootstrap Mean", "95% CI Lower", "95% CI Upper"],
    "shap_importance.csv": ["Feature", "Importance"],
    "grouped_shap_importance.csv": ["Feature", "Importance"],
    "shap_ranking_stability.csv": ["Feature", "Mean Rank", "Rank Std"],
    "shap_stability_runs.csv": ["Run", "Spearman Correlation"],
    "confusion_matrices.csv": ["Model", "TN", "FP", "FN", "TP"],
    "feature_selection_comparison.csv": ["Variant", "Precision", "Recall", "F1", "ROC-AUC", "ROC-AUC Std", "AP"],
    "preprocessing_comparison.csv": ["Variant", "Precision", "Recall", "F1", "ROC-AUC", "ROC-AUC Std", "AP"],
    "dataset_summary.csv": ["Item", "Value", "Source"],
}

# Research figures exported by the notebook as PDF (PNG copies rendered for the web).
FIGURES: dict[str, tuple[str, str]] = {
    "roc_curves": ("ROC curves, held-out test set", "Notebook step 35"),
    "pr_curves": ("Precision-recall curves, held-out test set", "Notebook step 35"),
    "final_confusion_matrix": ("Final confusion matrix, Logistic Regression", "Notebook step 41.2"),
    "threshold_optimization": ("Threshold analysis, out-of-fold training predictions", "Notebook step 39"),
    "grouped_shap_importance": ("Grouped SHAP importance by original feature", "Notebook step 37"),
    "shap_beeswarm": ("SHAP beeswarm, 500 test rows", "Notebook step 41.3"),
    "shap_waterfall": ("SHAP waterfall for one test participant", "Notebook step 41.3"),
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
    if "Model" in df.columns:
        df["Model"] = df["Model"].replace(_MODEL_ALIASES)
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
    """Mean |SHAP| per transformed (one-hot) column."""
    df = load("shap_importance.csv").copy()
    df["label"] = df["Feature"].map(pretty_feature)
    df["original"] = df["Feature"].map(original_feature)
    return df.sort_values("Importance", ascending=False).reset_index(drop=True)


def shap_grouped() -> pd.DataFrame:
    """Exact grouped SHAP importance exported by the notebook (step 37).

    For every test row the SHAP values of a variable's one-hot columns are summed
    first, then the mean absolute value is taken: mean_i |Σ_j φ_ij|.
    """
    df = load("grouped_shap_importance.csv").copy()
    df = df.rename(columns={"Feature": "original"})
    return df.sort_values("Importance", ascending=False).reset_index(drop=True)


def shap_stability() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-feature mean rank, per-bootstrap Spearman correlation), notebook step 38."""
    ranks = load("shap_ranking_stability.csv").sort_values("Mean Rank").reset_index(drop=True)
    return ranks, load("shap_stability_runs.csv")


def figure_path(stem: str, ext: str = "png") -> Path:
    path = FIGURES_DIR / f"{stem}.{ext}"
    if not path.exists():
        raise MissingResearchFile(f"Research figure missing: data/research/figures/{stem}.{ext}")
    return path


@lru_cache(maxsize=1)
def model_metadata() -> dict:
    return json.loads(config.METADATA_PATH.read_text())
