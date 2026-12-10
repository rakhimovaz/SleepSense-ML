"""The website is synchronised with the final ML package (SleepSense_FINAL_ML_Package.zip).

These tests pin the exported model, its metadata and input schema, and check that the
exported research tables agree with each other, so a partial or mixed-up update fails loudly.
"""
import numpy as np
import pandas as pd
import pytest

from sleepsense import config
from sleepsense import research_data as rd
from sleepsense.inference import get_service
from sleepsense.perf import synthetic_profiles
from sleepsense.schema import FEATURE_BY_NAME, FEATURE_ORDER, input_schema
from sleepsense.validation import validate_input

# SHA-256 of models/sleepsense_model.joblib in the final package (byte-identical to the previous export).
FINAL_MODEL_SHA256 = "d1ab1c535eaf3b2f1d5ea2d3c54db8487a0039e27e924c03426f5b91aea9074d"
TEST_N0, TEST_N1 = 8683, 1214


def _frame(n: int, seed: int) -> pd.DataFrame:
    """Synthetic profiles turned into model-ready rows by the app's own validation."""
    return pd.concat([validate_input(p).frame for p in synthetic_profiles(n, seed=seed)], ignore_index=True)


@pytest.fixture(scope="module")
def service():
    return get_service()


# ----------------------------------------------------------------------------- model + metadata
def test_deployed_model_is_the_final_export(service):
    assert service.sha256 == FINAL_MODEL_SHA256


def test_metadata_matches_deployed_model(service):
    meta = rd.model_metadata()
    clf = service.pipeline.named_steps["classifier"]
    assert meta["model"] == "Logistic Regression"
    assert meta["features"] == list(FEATURE_ORDER)
    assert meta["best_parameters"] == {"classifier__C": clf.C, "classifier__class_weight": clf.class_weight}
    assert meta["target_mapping"] == {"1": 0, "2": 1}
    assert meta["research_only"] is True


def test_app_uses_default_threshold_not_experimental_one(service):
    meta = rd.model_metadata()
    assert meta["default_threshold"] == 0.5 == config.DECISION_THRESHOLD
    assert meta["experimental_optimized_threshold"] != config.DECISION_THRESHOLD
    frame = _frame(400, seed=7)
    proba = service.predict_frame(frame)
    assert np.array_equal((proba > 0.5).astype(int), service.pipeline.predict(frame[list(FEATURE_ORDER)]))


def test_app_predictions_equal_raw_exported_pipeline(service):
    """The website path (validate -> predict) returns exactly what the exported pipeline returns."""
    profiles = synthetic_profiles(200, seed=11)
    frame = _frame(200, seed=11)
    raw = service.pipeline.predict_proba(frame[list(FEATURE_ORDER)])[:, 1]
    for i, row in enumerate(profiles):
        pred = service.predict(row)
        assert pred.probability == pytest.approx(raw[i], abs=1e-12)
        assert pred.predicted_class == int(service.pipeline.predict(frame.iloc[[i]][list(FEATURE_ORDER)])[0])


# ----------------------------------------------------------------------------- input schema
def test_input_schema_covers_exactly_the_model_features():
    assert list(input_schema()) == list(FEATURE_ORDER)


@pytest.mark.parametrize("name", FEATURE_ORDER)
def test_form_schema_agrees_with_exported_input_schema(name):
    exported, spec = input_schema()[name], FEATURE_BY_NAME[name]
    assert exported["type"] == spec.kind
    if spec.kind == "categorical":
        assert exported["allowed_values"] == sorted(spec.choices)
        assert exported["default"] in spec.choices
    else:
        # every value seen in training must be accepted by the form / API
        assert spec.min_value <= exported["observed_min"] and exported["observed_max"] <= spec.max_value
        assert exported["observed_min"] <= exported["default"] <= exported["observed_max"]


def test_schema_defaults_form_a_valid_profile(service):
    defaults = {k: v["default"] for k, v in input_schema().items()}
    item = validate_input(defaults)
    assert item.warnings == []
    assert 0 < service.predict_validated(item).probability < 1


def test_value_outside_training_range_warns_but_is_accepted():
    payload = {k: v["default"] for k, v in input_schema().items()}
    payload["2014BMI"] = 55.0  # inside the plausibility bound (60), above the observed max (49.8)
    item = validate_input(payload)
    assert any("outside the training data range" in w for w in item.warnings)


# ----------------------------------------------------------------------------- research tables
def test_final_metrics_agree_with_model_comparison():
    fm = rd.load("final_model_metrics.csv").set_index("Model")
    mc = rd.load("model_comparison.csv").set_index("Model")
    assert set(fm.index) == set(mc.index) == set(rd.MODEL_ORDER)
    for col in ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Average Precision"]:
        assert np.allclose(fm.loc[rd.MODEL_ORDER, col], mc.loc[rd.MODEL_ORDER, col], atol=1e-12)


@pytest.mark.parametrize("model", rd.MODEL_ORDER)
def test_confusion_matrix_reproduces_specificity_and_balanced_accuracy(model):
    cm = rd.load("confusion_matrices.csv").set_index("Model").loc[model]
    fm = rd.load("final_model_metrics.csv").set_index("Model").loc[model]
    spec = cm.TN / (cm.TN + cm.FP)
    rec = cm.TP / (cm.TP + cm.FN)
    assert spec == pytest.approx(fm["Specificity"], abs=1e-9)
    assert (spec + rec) / 2 == pytest.approx(fm["Balanced Accuracy"], abs=1e-9)


def test_bootstrap_intervals_contain_test_point_estimates():
    ci = rd.load("bootstrap_confidence_intervals.csv").set_index("Metric")
    lr = rd.load("final_model_metrics.csv").set_index("Model").loc["Logistic Regression"]
    for metric in ["ROC-AUC", "Average Precision", "Precision", "Recall", "F1-score", "Specificity"]:
        assert ci.loc[metric, "95% CI Lower"] <= lr[metric] <= ci.loc[metric, "95% CI Upper"]


def test_threshold_table_matches_metadata():
    th = rd.load("threshold_optimization.csv")
    best = th.loc[th["F1-score"].idxmax(), "Threshold"]
    assert best == pytest.approx(rd.model_metadata()["experimental_optimized_threshold"])
    assert (th["Threshold"].round(2) == 0.5).any()


def test_threshold_0_5_row_equals_cross_validation_of_selected_model():
    th = rd.load("threshold_optimization.csv")
    row = th[th["Threshold"].round(2) == 0.5].iloc[0]
    cv = rd.load("smote_comparison.csv").set_index("Model").loc["LR with class weighting"]
    # out-of-fold predictions at 0.5 vs mean of per-fold scores: same folds, close but not identical
    assert row["Recall"] == pytest.approx(cv["Recall"], abs=0.005)
    assert row["Precision"] == pytest.approx(cv["Precision"], abs=0.005)


def test_class_weighting_rows_are_the_selected_model_cv():
    cv = rd.load("cross_validation.csv").set_index("Model").loc["Logistic Regression"]
    sm = rd.load("smote_comparison.csv").set_index("Model").loc["LR with class weighting"]
    fs = rd.load("feature_selection_comparison.csv").set_index("Variant").loc["All features"]
    for a, b in [("ROC-AUC", "ROC-AUC"), ("Average Precision", "Average Precision"), ("Recall", "Recall")]:
        assert sm[a] == pytest.approx(cv[b], abs=1e-12)
    assert fs["ROC-AUC"] == pytest.approx(cv["ROC-AUC"], abs=1e-12)


def test_gender_subgroups_partition_the_test_set():
    g = rd.load("gender_subgroup_analysis.csv")
    assert sorted(g["Gender Code"]) == [1, 2]
    assert g["Samples"].sum() == TEST_N0 + TEST_N1
    assert g["Positive Cases"].sum() == TEST_N1


def test_grouped_shap_and_stability_rankings_agree():
    grouped = rd.shap_grouped()
    ranks, runs = rd.shap_stability()
    assert set(grouped["original"]) == set(FEATURE_ORDER) and len(grouped) == 13
    assert list(ranks["Feature"]) == list(grouped["original"])
    assert len(runs) == 100 and runs["Spearman Correlation"].min() > 0.99


def test_grouped_shap_is_at_most_sum_of_column_importances():
    """mean|Σφ| ≤ Σ mean|φ| (triangle inequality) - a consistency check between the two SHAP exports."""
    per_col = rd.shap_importance().groupby("original")["Importance"].sum()
    grouped = rd.shap_grouped().set_index("original")["Importance"]
    assert (grouped <= per_col.loc[grouped.index] + 1e-9).all()


@pytest.mark.parametrize("stem", list(rd.FIGURES))
def test_research_figures_are_shipped(stem):
    assert rd.figure_path(stem, "png").stat().st_size > 10_000
    assert rd.figure_path(stem, "pdf").stat().st_size > 1_000
