"""Input validation: turn untrusted user / API input into a model-ready row.

Rules
  * exactly the 13 model features; unknown fields are rejected
  * numeric values must be finite numbers inside the plausibility bounds
  * optional numeric values (FPG, HbA1c) may be blank -> NaN -> imputed by the pipeline
  * categorical values must be one of the codes the fitted encoder knows
  * SBP must be greater than DBP
Output is a one-row pandas DataFrame with the training column order and dtypes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .schema import FEATURE_BY_NAME, FEATURE_ORDER, FeatureSpec, observed_range


class ValidationError(ValueError):
    """Raised when input cannot be used for prediction. `errors` maps field -> message."""

    def __init__(self, errors: dict[str, str]):
        self.errors = errors
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))


@dataclass
class ValidatedInput:
    frame: pd.DataFrame
    values: dict[str, float | int | None]
    warnings: list[str] = field(default_factory=list)


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return isinstance(value, float) and math.isnan(value)


def _to_number(spec: FeatureSpec, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("must be a number, not true/false")
    try:
        number = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        raise ValueError(f"must be a number (got {value!r})") from None
    if not math.isfinite(number):
        raise ValueError("must be a finite number")
    if spec.min_value is not None and number < spec.min_value:
        raise ValueError(f"must be ≥ {spec.min_value:g} {spec.unit}".strip())
    if spec.max_value is not None and number > spec.max_value:
        raise ValueError(f"must be ≤ {spec.max_value:g} {spec.unit}".strip())
    return number


def _to_code(spec: FeatureSpec, value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("must be a category code, not true/false")
    try:
        number = float(value.strip() if isinstance(value, str) else value)
    except (TypeError, ValueError):
        raise ValueError(f"must be one of {sorted(spec.choices)} (got {value!r})") from None
    if not number.is_integer() or int(number) not in spec.choices:
        raise ValueError(f"must be one of {sorted(spec.choices)} (got {value!r})")
    return int(number)


def validate_input(payload: Mapping[str, Any]) -> ValidatedInput:
    if not isinstance(payload, Mapping):
        raise ValidationError({"__root__": "input must be a JSON object of feature values"})

    errors: dict[str, str] = {}
    unknown = sorted(set(payload) - set(FEATURE_ORDER))
    for name in unknown:
        errors[name] = "unknown field (the model uses exactly 13 named features)"

    values: dict[str, float | int | None] = {}
    for name in FEATURE_ORDER:
        spec = FEATURE_BY_NAME[name]
        raw = payload.get(name)
        if _is_blank(raw):
            if spec.required:
                errors[name] = "is required"
            else:
                values[name] = None
            continue
        try:
            values[name] = _to_number(spec, raw) if spec.kind == "numeric" else _to_code(spec, raw)
        except ValueError as exc:
            errors[name] = str(exc)

    sbp, dbp = values.get("2014SBP"), values.get("2014DBP")
    if "2014SBP" not in errors and "2014DBP" not in errors and sbp is not None and dbp is not None:
        if sbp <= dbp:
            errors["2014SBP"] = "systolic pressure must be greater than diastolic pressure"

    if errors:
        raise ValidationError(errors)

    warnings = [
        f"{FEATURE_BY_NAME[n].label} not provided: the model pipeline imputes the training median."
        for n in FEATURE_ORDER
        if values[n] is None
    ]
    for n in FEATURE_ORDER:
        rng, v = observed_range(n), values[n]
        if rng is not None and v is not None and not (rng[0] <= v <= rng[1]):
            spec = FEATURE_BY_NAME[n]
            warnings.append(f"{spec.label} {v:g} {spec.unit} is outside the training data range "
                            f"({rng[0]:g}-{rng[1]:g}); the model is extrapolating.")
    return ValidatedInput(frame=to_frame(values), values=values, warnings=warnings)


def to_frame(values: Mapping[str, float | int | None]) -> pd.DataFrame:
    """Build the one-row frame in training order. Categorical -> int64, numeric -> float64."""
    data = {}
    for name in FEATURE_ORDER:
        spec = FEATURE_BY_NAME[name]
        v = values[name]
        if spec.kind == "categorical":
            data[name] = pd.Series([v], dtype="int64")
        else:
            data[name] = pd.Series([np.nan if v is None else float(v)], dtype="float64")
    return pd.DataFrame(data, columns=list(FEATURE_ORDER))
