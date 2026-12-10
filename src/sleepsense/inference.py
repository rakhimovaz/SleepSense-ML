"""Model inference: load the exported pipeline once, check it, and predict.

The model is the team's trained scikit-learn Pipeline
(ColumnTransformer -> LogisticRegression, C=0.001, class_weight='balanced').
It is loaded as-is; nothing is retrained or modified here.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from . import config
from .schema import CLASS_NAMES, CLASS_SHORT, FEATURE_ORDER
from .validation import ValidatedInput, validate_input

log = logging.getLogger("sleepsense.inference")


class ModelLoadError(RuntimeError):
    """The model file is missing, unreadable or not the expected pipeline."""


@dataclass(frozen=True)
class Prediction:
    predicted_class: int
    class_name: str
    class_short: str
    probability: float          # model score P(class 1); NOT a calibrated clinical risk
    decision_threshold: float
    logit: float
    latency_ms: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "class_name": self.class_name,
            "class_short": self.class_short,
            "model_score": round(self.probability, 6),
            "decision_threshold": self.decision_threshold,
            "logit": round(self.logit, 6),
            "inference_latency_ms": round(self.latency_ms, 4),
            "warnings": list(self.warnings),
            "disclaimer": "Research prototype. Uncalibrated model score, not a clinical risk or diagnosis.",
        }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelService:
    def __init__(self, model_path: Path = config.MODEL_PATH, metadata_path: Path = config.METADATA_PATH):
        if not model_path.exists():
            raise ModelLoadError(f"Model file not found: {model_path}")
        if not metadata_path.exists():
            raise ModelLoadError(f"Model metadata not found: {metadata_path}")
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.pipeline = joblib.load(model_path)
            self.load_warnings = [str(w.message) for w in caught]
        except Exception as exc:  # noqa: BLE001 - any unpickling failure is a load error
            raise ModelLoadError(f"Could not load model: {exc}") from exc
        self.metadata: dict[str, Any] = json.loads(metadata_path.read_text())
        self.sha256 = _sha256(model_path)
        self.model_path = model_path
        self._check_compatibility()
        self._lock = threading.Lock()  # sklearn predict is thread-safe; lock only guards counters
        self.n_predictions = 0
        log.info("Model loaded sha256=%s warnings=%d", self.sha256[:12], len(self.load_warnings))

    # ------------------------------------------------------------------ checks
    def _check_compatibility(self) -> None:
        p = self.pipeline
        if not hasattr(p, "predict_proba") or not hasattr(p, "named_steps"):
            raise ModelLoadError("Loaded object is not a scikit-learn Pipeline with predict_proba")
        expected = list(self.metadata.get("features", []))
        if expected != list(FEATURE_ORDER):
            raise ModelLoadError("Metadata feature order differs from the application schema")
        if list(getattr(p, "feature_names_in_", [])) != expected:
            raise ModelLoadError("Model feature_names_in_ differ from metadata features")
        if [int(c) for c in p.classes_] != [0, 1]:
            raise ModelLoadError(f"Unexpected model classes: {p.classes_}")
        meta_threshold = self.metadata.get("default_threshold", config.DECISION_THRESHOLD)
        if float(meta_threshold) != config.DECISION_THRESHOLD:
            raise ModelLoadError(f"Metadata default_threshold {meta_threshold} differs from the app threshold "
                                 f"{config.DECISION_THRESHOLD}")
        clf = p.named_steps["classifier"]
        params = self.metadata.get("best_parameters", {})
        if "classifier__C" in params and float(clf.C) != float(params["classifier__C"]):
            raise ModelLoadError("Model C differs from metadata best_parameters")
        if "classifier__class_weight" in params and clf.class_weight != params["classifier__class_weight"]:
            raise ModelLoadError("Model class_weight differs from metadata best_parameters")

    # --------------------------------------------------------------- predicts
    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        """Raw P(class 1) for a validated frame (used by benchmarks)."""
        return self.pipeline.predict_proba(frame[list(FEATURE_ORDER)])[:, 1]

    def predict_validated(self, item: ValidatedInput) -> Prediction:
        start = time.perf_counter()
        proba = float(self.pipeline.predict_proba(item.frame)[0, 1])
        # LogisticRegression.predict returns class 1 iff decision_function > 0, i.e. iff
        # sigmoid > 0.5. Deriving it from proba avoids a second pipeline pass
        # (equivalence is checked in tests/test_inference.py).
        label = int(proba > config.DECISION_THRESHOLD)
        latency = (time.perf_counter() - start) * 1000
        with self._lock:
            self.n_predictions += 1
        logit = float(np.log(proba / (1 - proba)))
        return Prediction(
            predicted_class=label,
            class_name=CLASS_NAMES[label],
            class_short=CLASS_SHORT[label],
            probability=proba,
            decision_threshold=config.DECISION_THRESHOLD,
            logit=logit,
            latency_ms=latency,
            warnings=tuple(item.warnings),
        )

    def predict(self, payload: Mapping[str, Any]) -> Prediction:
        """Validate untrusted input, then predict. Raises ValidationError on bad input."""
        return self.predict_validated(validate_input(payload))

    def info(self) -> dict[str, Any]:
        clf = self.pipeline.named_steps["classifier"]
        return {
            "model": self.metadata.get("model"),
            "estimator": type(clf).__name__,
            "C": float(clf.C),
            "class_weight": clf.class_weight,
            "features": list(FEATURE_ORDER),
            "target": self.metadata.get("target"),
            "sha256": self.sha256,
            "trained_with_sklearn": self.metadata.get("sklearn_version"),
            "decision_threshold": config.DECISION_THRESHOLD,
            "experimental_optimized_threshold_not_used": self.metadata.get("experimental_optimized_threshold"),
            "target_mapping": self.metadata.get("target_mapping"),
            "target_mapping_verified_flag": self.metadata.get("target_mapping_verified"),
            "load_warnings": self.load_warnings,
        }


@lru_cache(maxsize=1)
def get_service() -> ModelService:
    """Process-wide singleton so the model is loaded once."""
    return ModelService()
