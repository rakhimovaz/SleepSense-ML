"""Input-validation and invalid-input tests."""
import math

import pytest

from sleepsense.schema import DEMO_PROFILE, FEATURE_ORDER
from sleepsense.validation import ValidationError, validate_input


def test_demo_profile_is_valid():
    item = validate_input(DEMO_PROFILE)
    assert list(item.frame.columns) == list(FEATURE_ORDER)
    assert item.frame.shape == (1, 13)
    assert str(item.frame["gender"].dtype) == "int64"
    assert str(item.frame["2014BMI"].dtype) == "float64"


@pytest.mark.parametrize("field", ["gender", "2014Age", "2014BMI", "2014SBP", "2014DBP", "2014smoking",
                                   "2014EX", "2014PA", "2014meals", "2014DF", "2014AI"])
def test_required_fields(field):
    p = dict(DEMO_PROFILE)
    del p[field]
    with pytest.raises(ValidationError) as exc:
        validate_input(p)
    assert field in exc.value.errors


@pytest.mark.parametrize("field", ["2014FPG", "2014HbA1c"])
@pytest.mark.parametrize("blank", [None, "", "  ", float("nan")])
def test_optional_fields_accept_blank(field, blank):
    p = {**DEMO_PROFILE, field: blank}
    item = validate_input(p)
    assert math.isnan(item.frame[field].iloc[0])
    assert item.warnings


@pytest.mark.parametrize("field,value", [
    ("2014Age", 40), ("2014Age", 75), ("2014Age", 200), ("2014BMI", 5), ("2014SBP", 400),
    ("2014HbA1c", 30), ("2014FPG", -1),
])
def test_out_of_range_rejected(field, value):
    with pytest.raises(ValidationError) as exc:
        validate_input({**DEMO_PROFILE, field: value})
    assert field in exc.value.errors


@pytest.mark.parametrize("field,value", [
    ("gender", 3), ("gender", 0), ("2014DF", 4), ("2014AI", 5), ("2014smoking", 1.5), ("2014EX", "yes"),
    ("gender", True),
])
def test_unknown_category_codes_rejected(field, value):
    with pytest.raises(ValidationError) as exc:
        validate_input({**DEMO_PROFILE, field: value})
    assert field in exc.value.errors


@pytest.mark.parametrize("value", ["abc", "inf", float("inf"), [1], {"a": 1}, True])
def test_non_numeric_rejected(value):
    with pytest.raises(ValidationError) as exc:
        validate_input({**DEMO_PROFILE, "2014BMI": value})
    assert "2014BMI" in exc.value.errors


def test_unknown_field_rejected():
    with pytest.raises(ValidationError) as exc:
        validate_input({**DEMO_PROFILE, "2015NRS": 2})
    assert "2015NRS" in exc.value.errors


def test_sbp_must_exceed_dbp():
    with pytest.raises(ValidationError) as exc:
        validate_input({**DEMO_PROFILE, "2014SBP": 80, "2014DBP": 90})
    assert "2014SBP" in exc.value.errors


def test_non_mapping_rejected():
    with pytest.raises(ValidationError):
        validate_input([1, 2, 3])


def test_numeric_strings_and_float_codes_accepted():
    item = validate_input({**DEMO_PROFILE, "2014Age": " 60 ", "gender": "1", "2014DF": 2.0})
    assert item.values["2014Age"] == 60.0
    assert item.values["gender"] == 1 and item.values["2014DF"] == 2


def test_all_errors_reported_at_once():
    with pytest.raises(ValidationError) as exc:
        validate_input({"gender": 9})
    assert len(exc.value.errors) >= 10
