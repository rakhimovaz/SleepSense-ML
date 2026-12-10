"""Central configuration: file locations and tunable defaults.

Every path is resolved relative to the repository root so the app, the API,
the tests and the benchmark scripts all read the same files.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT_DIR / "models"
MODEL_PATH = MODEL_DIR / "sleepsense_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
INPUT_SCHEMA_PATH = MODEL_DIR / "input_schema.json"

RESEARCH_DIR = ROOT_DIR / "data" / "research"
RESULTS_DIR = ROOT_DIR / "results"
LOG_DIR = ROOT_DIR / "logs"

# Local HTTP inference service (FastAPI + uvicorn) used for end-to-end tests.
API_HOST = os.environ.get("SLEEPSENSE_API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("SLEEPSENSE_API_PORT", "8765"))
API_BASE_URL = f"http://{API_HOST}:{API_PORT}"

# Decision threshold used by LogisticRegression.predict (fixed by scikit-learn). It must equal
# "default_threshold" in models/model_metadata.json; ModelService refuses to start otherwise.
# The notebook's "experimental_optimized_threshold" (0.49) is a research result only and is NOT used.
DECISION_THRESHOLD = 0.5

# Hard safety bounds for the load generator, so a demo can never run away.
MAX_CONCURRENCY = 256
MAX_REQUESTS_PER_LEVEL = 5000
MAX_TIMEOUT_S = 10.0

# Default service-level objective used to define the "breaking point".
DEFAULT_SLO_P95_MS = 250.0
DEFAULT_SLO_ERROR_RATE = 0.01  # 1 %

# Where this process runs. Streamlit Community Cloud mounts apps under /mount/src.
# Live performance numbers are only comparable with the paper when DEPLOYMENT == "local".
DEPLOYMENT = os.environ.get("SLEEPSENSE_DEPLOYMENT") or (
    "streamlit-cloud" if str(ROOT_DIR).startswith("/mount/src") else "local")

# The locally measured benchmark run reported in the paper (docs/ENVIRONMENT.md).
PAPER_RUN_ID = "paper-20261210-042509-10ad"

GITHUB_URL = os.environ.get("SLEEPSENSE_GITHUB_URL", "https://github.com/rakhimovaz/SleepSense-ML")
