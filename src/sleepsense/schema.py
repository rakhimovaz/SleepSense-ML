"""Input schema for the trained SleepSense model (single source of truth).

Feature names, their ORDER and the categorical codes are taken from:
  * models/model_metadata.json            -> feature list and order
  * the fitted OneHotEncoder in the model  -> allowed category codes
  * Dryad "Usage notes" of the source data -> meaning of each code
    https://doi.org/10.5061/dryad.31zcrjdjn  (Hidaka et al., 2020)

The codebook does NOT state units for the numeric variables. The units shown
below are marked "inferred": they are the conventional units for Japanese
specified health check-ups and agree with the medians stored in the fitted
model (e.g. SBP 128, FPG 96, HbA1c 5.6). Plausibility bounds are engineering
safety limits chosen by the SleepSense team, widened where needed so that every
value observed in the training data (models/input_schema.json) is accepted.
Age is restricted to the observed training range (41-74). Values outside the
observed training range of other variables are accepted with an extrapolation
warning.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

from . import config

DATA_SOURCE_URL = "https://doi.org/10.5061/dryad.31zcrjdjn"
ARTICLE_DOI_URL = "https://doi.org/10.1136/bmjopen-2020-037613"

TARGET_NAME = "2015NRS"
# Mapping code 1 -> absent, 2 -> present (notebook step 31, consistent with the Dryad usage notes).
# The exported model_metadata.json still records target_mapping_verified = false, so the UI
# reports the mapping as "documented, flag not set" rather than as verified.
CLASS_NAMES = {0: "Non-restorative sleep not predicted", 1: "Non-restorative sleep predicted"}
CLASS_SHORT = {0: "NRS absent", 1: "NRS present"}


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    group: Literal["Demographic", "Health", "Lifestyle"]
    kind: Literal["numeric", "categorical"]
    help: str
    unit: str = ""
    unit_note: str = ""
    min_value: float | None = None
    max_value: float | None = None
    step: float | None = None
    required: bool = True
    choices: dict[int, str] = field(default_factory=dict)


_UNIT_NOTE = "Unit not stated in the dataset codebook; inferred from Japanese check-up conventions."

FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        "gender", "Gender", "Demographic", "categorical",
        "Sex as recorded in the check-up data.",
        choices={1: "Male", 2: "Female"},
    ),
    FeatureSpec(
        "2014Age", "Age", "Demographic", "numeric",
        "Age in 2014. The model was trained only on ages 41-74, so other ages are rejected.",
        unit="years", min_value=41, max_value=74, step=1,
    ),
    FeatureSpec(
        "2014BMI", "Body-mass index", "Health", "numeric",
        "BMI in 2014 (weight / height²).",
        unit="kg/m²", unit_note=_UNIT_NOTE, min_value=10, max_value=60, step=0.1,
    ),
    FeatureSpec(
        "2014SBP", "Systolic blood pressure", "Health", "numeric",
        "Systolic blood pressure in 2014. Must be higher than diastolic.",
        unit="mmHg", unit_note=_UNIT_NOTE, min_value=60, max_value=260, step=1,
    ),
    FeatureSpec(
        "2014DBP", "Diastolic blood pressure", "Health", "numeric",
        "Diastolic blood pressure in 2014.",
        unit="mmHg", unit_note=_UNIT_NOTE, min_value=30, max_value=160, step=1,
    ),
    FeatureSpec(
        "2014FPG", "Fasting plasma glucose", "Health", "numeric",
        "Fasting plasma glucose in 2014. Optional: the training data had missing values, "
        "which the model's pipeline fills with the training median.",
        unit="mg/dL", unit_note=_UNIT_NOTE, min_value=28, max_value=500, step=1, required=False,
    ),
    FeatureSpec(
        "2014HbA1c", "HbA1c", "Health", "numeric",
        "Haemoglobin A1c in 2014. Optional: missing values are filled with the training median.",
        unit="%", unit_note=_UNIT_NOTE, min_value=2.3, max_value=15, step=0.1, required=False,
    ),
    FeatureSpec(
        "2014smoking", "Smoking habit", "Lifestyle", "categorical",
        "Current smoking habit.", choices={1: "Present", 2: "Absent"},
    ),
    FeatureSpec(
        "2014EX", "Exercise habit", "Lifestyle", "categorical",
        "Exercise habit as defined by the check-up questionnaire.",
        choices={1: "Present", 2: "Absent"},
    ),
    FeatureSpec(
        "2014PA", "Physical-activity habit", "Lifestyle", "categorical",
        "Physical-activity habit as defined by the check-up questionnaire.",
        choices={1: "Present", 2: "Absent"},
    ),
    FeatureSpec(
        "2014meals", "Meals close to bedtime", "Lifestyle", "categorical",
        "Habit of eating meals close to bedtime.", choices={1: "Present", 2: "Absent"},
    ),
    FeatureSpec(
        "2014DF", "Drinking frequency", "Lifestyle", "categorical",
        "How often alcohol is consumed.",
        choices={1: "Every day", 2: "Sometimes", 3: "Rarely drink (cannot drink)"},
    ),
    FeatureSpec(
        "2014AI", "Alcohol intake per day", "Lifestyle", "categorical",
        "Alcohol amount on a drinking day (codebook unit: glasses).",
        choices={1: "< 1 glass", 2: "1-2 glasses", 3: "2-3 glasses", 4: "≥ 3 glasses"},
    ),
)

FEATURE_ORDER: tuple[str, ...] = tuple(f.name for f in FEATURES)
FEATURE_BY_NAME: dict[str, FeatureSpec] = {f.name: f for f in FEATURES}
NUMERIC_FEATURES = tuple(f.name for f in FEATURES if f.kind == "numeric")
CATEGORICAL_FEATURES = tuple(f.name for f in FEATURES if f.kind == "categorical")

# Clearly synthetic example used by "Load demo profile". It is NOT a real person.
DEMO_PROFILE: dict[str, float | int] = {
    "gender": 2,
    "2014Age": 58,
    "2014BMI": 22.4,
    "2014SBP": 124,
    "2014DBP": 78,
    "2014FPG": 94,
    "2014HbA1c": 5.5,
    "2014smoking": 2,
    "2014EX": 1,
    "2014PA": 2,
    "2014meals": 1,
    "2014DF": 2,
    "2014AI": 1,
}


def pretty_feature(transformed_name: str) -> str:
    """Turn 'cat__2014EX_2' / 'num__2014Age' into a readable label."""
    prefix, _, rest = transformed_name.partition("__")
    if prefix == "num":
        return FEATURE_BY_NAME[rest].label if rest in FEATURE_BY_NAME else rest
    base, _, code = rest.rpartition("_")
    spec = FEATURE_BY_NAME.get(base)
    if spec is None:
        return transformed_name
    meaning = spec.choices.get(int(code), f"code {code}") if code.isdigit() else code
    return f"{spec.label} = {meaning}"


def original_feature(transformed_name: str) -> str:
    """Map 'cat__2014EX_2' -> '2014EX' and 'num__2014Age' -> '2014Age'."""
    prefix, _, rest = transformed_name.partition("__")
    return rest if prefix == "num" else rest.rpartition("_")[0]


@lru_cache(maxsize=1)
def input_schema() -> dict[str, dict[str, Any]]:
    """Training-data schema exported with the final model (notebook step 42.1)."""
    return json.loads(config.INPUT_SCHEMA_PATH.read_text())


def observed_range(name: str) -> tuple[float, float] | None:
    """(min, max) of a numeric feature in the training data, or None if unavailable."""
    try:
        entry = input_schema().get(name, {})
    except FileNotFoundError:
        return None
    if entry.get("type") != "numeric":
        return None
    return float(entry["observed_min"]), float(entry["observed_max"])
