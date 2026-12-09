"""Local HTTP inference service (FastAPI).

Endpoints
  GET  /health    liveness + model hash (also the "no-model" baseline for stress tests)
  POST /predict   validate 13 features -> model score, class
  GET  /metrics   process memory (RSS) and request counters, sampled by the load tester

Run:  python -m uvicorn sleepsense.api:app --app-dir src --port 8765
"""
from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Any

import psutil
from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse

from .inference import ModelLoadError, get_service
from .logging_setup import setup_logging
from .validation import ValidationError

setup_logging()
log = logging.getLogger("sleepsense.api")

_PROCESS = psutil.Process(os.getpid())
_STARTED = time.time()
_lock = threading.Lock()
_counters = {"predict_ok": 0, "predict_invalid": 0, "predict_error": 0}


def _count(key: str) -> None:
    with _lock:
        _counters[key] += 1


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        get_service()  # load the model once, before traffic arrives
    except ModelLoadError:
        log.exception("Model failed to load at startup")
    yield


app = FastAPI(title="SleepSense inference API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        sha = get_service().sha256[:12]
        return {"status": "ok", "model_sha256": sha}
    except ModelLoadError as exc:
        return JSONResponse(status_code=503, content={"status": "model_unavailable", "detail": str(exc)})


@app.post("/predict")
def predict(payload: dict[str, Any] = Body(...)) -> Any:
    try:
        result = get_service().predict(payload)
    except ValidationError as exc:
        _count("predict_invalid")
        return JSONResponse(status_code=422, content={"error": "invalid_input", "fields": exc.errors})
    except ModelLoadError as exc:
        _count("predict_error")
        log.error("Prediction refused, model unavailable: %s", exc)
        return JSONResponse(status_code=503, content={"error": "model_unavailable"})
    except Exception:  # noqa: BLE001 - never leak a stack trace to the client
        _count("predict_error")
        log.exception("Unexpected prediction failure")
        return JSONResponse(status_code=500, content={"error": "internal_error"})
    _count("predict_ok")
    return result.to_dict()


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    with _lock:
        counters = dict(_counters)
    return {
        "pid": _PROCESS.pid,
        "rss_mb": _PROCESS.memory_info().rss / 2**20,
        "cpu_percent": _PROCESS.cpu_percent(interval=None),
        "threads": _PROCESS.num_threads(),
        "uptime_s": time.time() - _STARTED,
        **counters,
    }
