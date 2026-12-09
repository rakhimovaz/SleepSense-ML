"""Research files exist, have expected columns, and are internally consistent."""
import pytest

from sleepsense import research_data as rd

TEST_N0, TEST_N1 = 8683, 1214


@pytest.mark.parametrize("name", list(rd.EXPECTED_COLUMNS))
def test_research_file_loads(name):
    assert len(rd.load(name)) > 0


def test_missing_file_gives_clear_error(tmp_path):
    with pytest.raises(rd.MissingResearchFile):
        rd.load("model_comparison.csv", tmp_path)


@pytest.mark.parametrize("model", rd.MODEL_ORDER)
def test_confusion_matrices_reproduce_exported_metrics(model):
    """Transcribed / derived matrices must reproduce model_comparison.csv exactly (to 1e-4)."""
    cm = rd.load("confusion_matrices.csv").set_index("Model").loc[model]
    mc = rd.load("model_comparison.csv").set_index("Model").loc[model]
    assert cm.TN + cm.FP == TEST_N0 and cm.FN + cm.TP == TEST_N1
    acc = (cm.TP + cm.TN) / (TEST_N0 + TEST_N1)
    rec = cm.TP / (cm.TP + cm.FN)
    prec = cm.TP / (cm.TP + cm.FP) if cm.TP + cm.FP else 0.0
    assert acc == pytest.approx(mc["Accuracy"], abs=1e-4)
    assert rec == pytest.approx(mc["Recall"], abs=1e-4)
    assert prec == pytest.approx(mc["Precision"], abs=1e-4)


def test_cv_summary_matches_folds():
    folds = rd.load("cross_validation_folds.csv")
    summ = rd.load("cross_validation.csv").set_index("Model")
    for model, g in folds.groupby("Model"):
        assert g["roc_auc"].mean() == pytest.approx(summ.loc[model, "ROC-AUC"], abs=1e-9)
        assert len(g) == 5


def test_shap_covers_all_transformed_features():
    df = rd.shap_importance()
    assert len(df) == 23 and (df["Importance"] >= 0).all()
    assert set(rd.shap_grouped()["original"]) == {
        "gender", "2014Age", "2014BMI", "2014SBP", "2014DBP", "2014FPG", "2014HbA1c", "2014smoking",
        "2014EX", "2014PA", "2014meals", "2014DF", "2014AI"}
