"""Model loading, compatibility and prediction-consistency tests."""
import json

import numpy as np
import pandas as pd
import pytest

from sleepsense import config
from sleepsense.explain import explain
from sleepsense.inference import ModelLoadError, ModelService, get_service
from sleepsense.perf import synthetic_profiles
from sleepsense.schema import CATEGORICAL_FEATURES, DEMO_PROFILE, FEATURE_BY_NAME, FEATURE_ORDER
from sleepsense.validation import to_frame, validate_input


@pytest.fixture(scope="module")
def service():
    return get_service()


def test_model_loads_without_version_warnings(service):
    assert service.load_warnings == []


def test_model_is_the_exported_logistic_regression(service):
    clf = service.pipeline.named_steps["classifier"]
    assert type(clf).__name__ == "LogisticRegression"
    assert clf.C == pytest.approx(0.001)
    assert clf.class_weight == "balanced"


def test_feature_order_matches_metadata_and_model(service):
    meta = json.loads(config.METADATA_PATH.read_text())
    assert meta["features"] == list(FEATURE_ORDER) == list(service.pipeline.feature_names_in_)
    assert len(FEATURE_ORDER) == 13


def test_schema_categories_match_fitted_encoder(service):
    pre = service.pipeline.named_steps["preprocessing"]
    enc = pre.named_transformers_["cat"].named_steps["encoder"]
    cat_cols = [c for n, _, cols in pre.transformers_ if n == "cat" for c in cols]
    for col, cats in zip(cat_cols, enc.categories_):
        assert sorted(FEATURE_BY_NAME[col].choices) == [int(c) for c in cats], col
    assert set(cat_cols) == set(CATEGORICAL_FEATURES)


def test_missing_model_file_raises_clear_error(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        ModelService(model_path=tmp_path / "nope.joblib")


def test_corrupt_model_file_raises_clear_error(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a pickle")
    with pytest.raises(ModelLoadError, match="Could not load"):
        ModelService(model_path=bad)


def test_prediction_matches_raw_pipeline(service):
    """App prediction == pipeline.predict / predict_proba on the same frame."""
    profiles = synthetic_profiles(300, seed=7)
    frame = pd.concat([to_frame(p) for p in profiles], ignore_index=True)
    raw_proba = service.pipeline.predict_proba(frame)[:, 1]
    raw_label = service.pipeline.predict(frame)
    for i, p in enumerate(profiles):
        pred = service.predict(p)
        assert pred.probability == pytest.approx(raw_proba[i], abs=1e-12)
        assert pred.predicted_class == raw_label[i]


def test_prediction_is_deterministic(service):
    a = service.predict(DEMO_PROFILE)
    b = service.predict(dict(DEMO_PROFILE))
    assert a.probability == b.probability and a.predicted_class == b.predicted_class


def test_string_inputs_give_same_prediction(service):
    as_strings = {k: str(v) for k, v in DEMO_PROFILE.items()}
    assert service.predict(as_strings).probability == pytest.approx(service.predict(DEMO_PROFILE).probability)


def test_optional_missing_values_are_imputed_like_training(service):
    """Blank FPG must give the same output as the training median the pipeline stored."""
    pre = service.pipeline.named_steps["preprocessing"]
    num_cols = [c for n, _, cols in pre.transformers_ if n == "num" for c in cols]
    medians = dict(zip(num_cols, pre.named_transformers_["num"].named_steps["imputer"].statistics_))
    blank = {**DEMO_PROFILE, "2014FPG": None}
    filled = {**DEMO_PROFILE, "2014FPG": medians["2014FPG"]}
    assert service.predict(blank).probability == pytest.approx(service.predict(filled).probability, abs=1e-12)


def test_explanation_sums_exactly_to_model_logit(service):
    for p in synthetic_profiles(50, seed=3):
        item = validate_input(p)
        e = explain(service, item)
        pred = service.predict_validated(item)
        assert e.reference_logit + e.table["contribution"].sum() == pytest.approx(pred.logit, abs=1e-9)
        assert e.logit == pytest.approx(pred.logit, abs=1e-9)


def test_scores_are_valid_probabilities(service):
    frame = pd.concat([to_frame(p) for p in synthetic_profiles(500, seed=11)], ignore_index=True)
    proba = service.predict_frame(frame)
    assert np.all((proba > 0) & (proba < 1))
