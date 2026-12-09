"""HTTP API functional tests (in-process TestClient) and harness tests against a live server."""
import socket
import subprocess
import sys
import time

import pytest
import requests
from fastapi.testclient import TestClient

from sleepsense import config
from sleepsense.api import app
from sleepsense.perf import StressConfig, StressRunner, run_inference_benchmark, synthetic_profiles
from sleepsense.inference import get_service
from sleepsense.schema import DEMO_PROFILE


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_valid(client):
    r = client.post("/predict", json=DEMO_PROFILE)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] in (0, 1)
    assert 0 < body["model_score"] < 1
    assert "not a clinical" in body["disclaimer"]
    assert body["model_score"] == pytest.approx(get_service().predict(DEMO_PROFILE).probability, abs=1e-6)


@pytest.mark.parametrize("payload", [{"gender": 7}, {**DEMO_PROFILE, "2014Age": "abc"}, {**DEMO_PROFILE, "x": 1}, {}])
def test_predict_invalid_returns_422_with_fields(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_input" and r.json()["fields"]


def test_predict_malformed_body(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_metrics(client):
    m = client.get("/metrics").json()
    assert m["rss_mb"] > 0 and m["predict_ok"] >= 1


def test_inference_benchmark_produces_raw_and_summary():
    raw, summary = run_inference_benchmark(get_service(), batch_sizes=(1, 10), repeats=5, warmup=1)
    assert len(raw) == 10 and set(summary["batch_size"]) == {1, 10}
    assert (raw["latency_ms"] > 0).all() and (summary["n_runs"] == 5).all()


def test_synthetic_workload_is_reproducible_and_valid():
    from sleepsense.validation import validate_input
    a, b = synthetic_profiles(20, seed=1), synthetic_profiles(20, seed=1)
    assert a == b
    for p in a:
        validate_input(p)


def test_stress_config_bounds():
    with pytest.raises(ValueError):
        StressConfig(levels=(1, 10_000)).validate()
    with pytest.raises(ValueError):
        StressConfig(requests_per_level=0).validate()
    with pytest.raises(ValueError):
        StressConfig(endpoint="/shutdown").validate()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_server():
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "sleepsense.api:app", "--app-dir",
                             str(config.ROOT_DIR / "src"), "--port", str(port), "--log-level", "warning"])
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            if requests.get(url + "/health", timeout=0.5).ok:
                break
        except requests.RequestException:
            time.sleep(0.25)
    yield url
    proc.terminate()
    proc.wait(10)


def test_stress_runner_end_to_end(live_server, tmp_path):
    r = StressRunner(StressConfig(base_url=live_server, levels=(1, 4), requests_per_level=40,
                                  invalid_fraction=0.2, recovery_requests=10, label="pytest"))
    r.start()
    r.join(60)
    assert r.status == "finished", r.message
    rec = r.records()
    assert len(rec) == 2 * 40 + 10
    assert (rec["outcome"] == "error").sum() == 0
    assert (rec["outcome"] == "rejected_as_expected").sum() > 0
    paths = r.save(tmp_path)
    assert all(p.exists() for p in paths.values())


def test_stress_runner_reports_unreachable_server():
    r = StressRunner(StressConfig(base_url=f"http://127.0.0.1:{_free_port()}", levels=(1,), requests_per_level=5))
    r.start()
    r.join(10)
    assert r.status == "failed" and "not reachable" in r.message


def test_tiny_timeout_counts_failures_instead_of_crashing(live_server):
    """Fault injection: an impossible timeout must surface as recorded errors, not an exception."""
    r = StressRunner(StressConfig(base_url=live_server, levels=(8,), requests_per_level=40, timeout_s=0.05,
                                  slo_p95_ms=10_000, recovery_requests=0, label="pytest-timeout"))
    r.start()
    r.join(60)
    assert r.status == "finished"
    assert len(r.records()) == 40  # every request recorded, success or failure
