"""Exact per-prediction explanation for the linear model.

For logistic regression the log-odds is a sum:  logit(x) = b + Σ_j w_j · x_j
where x_j are the transformed features (standardised numbers + one-hot codes).
We compare the input to a REFERENCE profile r built only from the fitted model:
  * numeric features   -> training mean (standardised value 0)
  * categorical features -> most frequent training category (imputer statistic)
Then  logit(x) = logit(r) + Σ_f c_f   with   c_f = Σ_{j in f} w_j · (x_j − r_j).
This decomposition is exact (verified by tests). It is closely related to linear
SHAP, which uses the background MEAN instead of the most frequent category, so
the numbers are not identical to SHAP values and are labelled differently in the UI.
They describe what the MODEL does, not what causes non-restorative sleep.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .inference import ModelService
from .schema import FEATURE_BY_NAME, FEATURE_ORDER, original_feature
from .validation import ValidatedInput, to_frame


@dataclass(frozen=True)
class Explanation:
    reference_logit: float
    logit: float
    table: pd.DataFrame  # feature, label, value_text, contribution


def reference_values(service: ModelService) -> dict[str, float | int]:
    pre = service.pipeline.named_steps["preprocessing"]
    num_pipe, cat_pipe = pre.named_transformers_["num"], pre.named_transformers_["cat"]
    num_cols = [c for n, _, cols in pre.transformers_ if n == "num" for c in cols]
    cat_cols = [c for n, _, cols in pre.transformers_ if n == "cat" for c in cols]
    ref: dict[str, float | int] = {}
    for col, mean in zip(num_cols, num_pipe.named_steps["scaler"].mean_):
        ref[col] = float(mean)
    for col, mode in zip(cat_cols, cat_pipe.named_steps["imputer"].statistics_):
        ref[col] = int(mode)
    return ref


def _transform(service: ModelService, frame: pd.DataFrame) -> np.ndarray:
    out = service.pipeline.named_steps["preprocessing"].transform(frame)
    return np.asarray(out.toarray() if hasattr(out, "toarray") else out, dtype=float)[0]


def explain(service: ModelService, item: ValidatedInput) -> Explanation:
    pre = service.pipeline.named_steps["preprocessing"]
    clf = service.pipeline.named_steps["classifier"]
    w, b = clf.coef_[0], float(clf.intercept_[0])
    names = pre.get_feature_names_out()

    ref = reference_values(service)
    x = _transform(service, item.frame)
    r = _transform(service, to_frame(ref))

    groups = np.array([original_feature(n) for n in names])
    rows = []
    for feat in FEATURE_ORDER:
        mask = groups == feat
        spec = FEATURE_BY_NAME[feat]
        value = item.values[feat]
        if value is None:
            value_text = "not given (imputed)"
        elif spec.kind == "categorical":
            value_text = spec.choices[int(value)]
        else:
            value_text = f"{value:g} {spec.unit}".strip()
        ref_v = ref[feat]
        ref_text = spec.choices[int(ref_v)] if spec.kind == "categorical" else f"{ref_v:.1f} {spec.unit}".strip()
        rows.append({
            "feature": feat,
            "label": spec.label,
            "value_text": value_text,
            "reference_text": ref_text,
            "contribution": float(np.dot(w[mask], x[mask] - r[mask])),
        })
    table = pd.DataFrame(rows).sort_values("contribution", key=np.abs, ascending=False).reset_index(drop=True)
    return Explanation(reference_logit=float(b + w @ r), logit=float(b + w @ x), table=table)
