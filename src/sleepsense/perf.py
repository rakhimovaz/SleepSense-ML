"""Performance harness: in-process model benchmark and HTTP stress test.

Two different questions, kept apart on purpose:
  1. Model inference benchmark  - how fast is the pipeline itself? (no network, no validation)
  2. End-to-end stress test     - how does the HTTP service (JSON parse -> validation ->
                                   model -> JSON response) behave as concurrency rises?

All measurements are real wall-clock timings (time.perf_counter). Every request is
recorded, including failures, and can be exported as CSV.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import logging
import os
import platform
import subprocess
import threading
import time
import tracemalloc
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import psutil
import requests

from . import config
from .schema import CATEGORICAL_FEATURES, FEATURE_BY_NAME, FEATURE_ORDER

log = logging.getLogger("sleepsense.perf")


# --------------------------------------------------------------------------- workload
def synthetic_profiles(n: int, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministic, valid, clearly synthetic inputs (fixed workload for repeatability)."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        dbp = int(rng.integers(55, 100))
        row: dict[str, Any] = {
            "2014Age": int(rng.integers(41, 75)),
            "2014BMI": round(float(rng.uniform(17, 35)), 1),
            "2014DBP": dbp,
            "2014SBP": dbp + int(rng.integers(25, 70)),
            "2014FPG": int(rng.integers(75, 160)),
            "2014HbA1c": round(float(rng.uniform(4.6, 8.0)), 1),
        }
        for name in CATEGORICAL_FEATURES:
            row[name] = int(rng.choice(sorted(FEATURE_BY_NAME[name].choices)))
        rows.append({k: row[k] for k in FEATURE_ORDER})
    return rows


INVALID_PAYLOADS: tuple[dict[str, Any], ...] = (
    {"2014Age": 200},                                  # out of range + missing fields
    {"gender": 7, "2014Age": "abc"},                   # unknown code, not a number
    {"unexpected_field": 1},                           # unknown field
)


# --------------------------------------------------------------------------- environment
def environment_info() -> dict[str, Any]:
    def pkg(name: str) -> str:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return "not installed"

    cpu = platform.processor()
    if platform.system() == "Darwin":
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True, timeout=2).stdout.strip() or cpu
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "os": f"{platform.system()} {platform.release()} ({platform.platform()})",
        "machine": platform.machine(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "python": platform.python_version(),
        **{f"pkg_{p}": pkg(p) for p in ("scikit-learn", "numpy", "pandas", "fastapi", "uvicorn",
                                         "streamlit", "requests", "psutil")},
        "network": "loopback (127.0.0.1), client and server on the same machine",
    }


def save_csv(df: pd.DataFrame, stem: str, run_id: str, directory: Path = config.RESULTS_DIR) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}_{run_id}.csv"
    df.to_csv(path, index=False)
    return path


def new_run_id(prefix: str) -> str:
    return f"{prefix}-{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


def describe(latencies: np.ndarray) -> dict[str, float]:
    if latencies.size == 0:
        return {k: float("nan") for k in ("mean_ms", "sd_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms")}
    return {
        "mean_ms": float(latencies.mean()),
        "sd_ms": float(latencies.std(ddof=1)) if latencies.size > 1 else 0.0,
        "p50_ms": float(np.percentile(latencies, 50)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "p99_ms": float(np.percentile(latencies, 99)),
        "max_ms": float(latencies.max()),
    }


# --------------------------------------------------------------------------- 1. model benchmark
def run_inference_benchmark(
    service,
    batch_sizes: tuple[int, ...] = (1, 10, 100, 1000),
    repeats: int = 30,
    warmup: int = 5,
    seed: int = 42,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time service.predict_frame on fixed synthetic batches. Returns (raw, summary)."""
    from .validation import to_frame

    run_id = new_run_id("bench")
    profiles = synthetic_profiles(max(batch_sizes), seed)
    full = pd.concat([to_frame(p) for p in profiles], ignore_index=True)
    proc = psutil.Process()
    raw: list[dict[str, Any]] = []
    total = len(batch_sizes) * repeats
    done = 0
    for bs in batch_sizes:
        batch = full.iloc[:bs]
        for _ in range(warmup):
            service.predict_frame(batch)
        tracemalloc.start()
        service.predict_frame(batch)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        for rep in range(1, repeats + 1):
            t0 = time.perf_counter()
            service.predict_frame(batch)
            elapsed = (time.perf_counter() - t0) * 1000
            raw.append({
                "run_id": run_id,
                "timestamp": dt.datetime.now().isoformat(timespec="milliseconds"),
                "batch_size": bs,
                "repeat": rep,
                "latency_ms": elapsed,
                "per_row_ms": elapsed / bs,
                "throughput_rows_s": bs / (elapsed / 1000),
                "rss_mb": proc.memory_info().rss / 2**20,
                "tracemalloc_peak_mb": peak / 2**20,
            })
            done += 1
            if progress:
                progress(done / total, f"batch {bs}: repeat {rep}/{repeats}")
    raw_df = pd.DataFrame(raw)
    summary = []
    for bs, g in raw_df.groupby("batch_size"):
        stats = describe(g["latency_ms"].to_numpy())
        summary.append({
            "run_id": run_id, "batch_size": bs, "n_runs": len(g), **stats,
            "throughput_rows_s_mean": g["throughput_rows_s"].mean(),
            "throughput_rows_s_sd": g["throughput_rows_s"].std(ddof=1),
            "rss_mb_max": g["rss_mb"].max(),
            "tracemalloc_peak_mb": g["tracemalloc_peak_mb"].iloc[0],
        })
    return raw_df, pd.DataFrame(summary)


# --------------------------------------------------------------------------- 2. HTTP stress test
@dataclass
class StressConfig:
    base_url: str = config.API_BASE_URL
    endpoint: str = "/predict"               # "/predict" or "/health" (framework-only baseline)
    levels: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
    requests_per_level: int = 300
    timeout_s: float = 2.0
    slo_p95_ms: float = config.DEFAULT_SLO_P95_MS
    slo_error_rate: float = config.DEFAULT_SLO_ERROR_RATE
    invalid_fraction: float = 0.0            # fault injection: share of malformed requests
    stop_on_break: bool = True
    recovery_requests: int = 50
    seed: int = 42
    label: str = "stress"

    def validate(self) -> None:
        if not self.levels or any(c < 1 or c > config.MAX_CONCURRENCY for c in self.levels):
            raise ValueError(f"concurrency levels must be between 1 and {config.MAX_CONCURRENCY}")
        if not 1 <= self.requests_per_level <= config.MAX_REQUESTS_PER_LEVEL:
            raise ValueError(f"requests per level must be 1..{config.MAX_REQUESTS_PER_LEVEL}")
        if not 0.05 <= self.timeout_s <= config.MAX_TIMEOUT_S:
            raise ValueError(f"timeout must be 0.05..{config.MAX_TIMEOUT_S} s")
        if not 0 <= self.invalid_fraction <= 0.5:
            raise ValueError("invalid fraction must be 0..0.5")
        if self.endpoint not in ("/predict", "/health"):
            raise ValueError("endpoint must be /predict or /health")


class StressRunner:
    """Runs a stepped concurrency ramp in a background thread; safe to poll from a UI."""

    def __init__(self, cfg: StressConfig):
        cfg.validate()
        self.cfg = cfg
        self.run_id = new_run_id(cfg.label)
        self.status = "idle"
        self.message = ""
        self.breaking_point: dict[str, Any] | None = None
        self.recovery: dict[str, Any] | None = None
        self._records: list[dict[str, Any]] = []
        self._summaries: list[dict[str, Any]] = []
        self._memory: list[dict[str, Any]] = []
        self._logs: collections.deque[str] = collections.deque(maxlen=300)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._local = threading.local()
        self.current_level: int | None = None
        self.started_at: float | None = None
        self.env = environment_info()

    # ---------------------------------------------------------------- public API
    def start(self) -> None:
        self.status = "running"
        self.started_at = time.time()
        self._thread = threading.Thread(target=self._run, name=f"stress-{self.run_id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self.status == "running":
            self.status = "stopping"
            self._log("Stop requested by user; finishing in-flight requests")
        self._stop.set()

    def join(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    @property
    def done(self) -> bool:
        return self.status in ("finished", "stopped", "failed")

    def records(self) -> pd.DataFrame:
        with self._lock:
            return pd.DataFrame(list(self._records))

    def summaries(self) -> pd.DataFrame:
        with self._lock:
            return pd.DataFrame(list(self._summaries))

    def memory(self) -> pd.DataFrame:
        with self._lock:
            return pd.DataFrame(list(self._memory))

    def logs(self) -> list[str]:
        with self._lock:
            return list(self._logs)

    def save(self, directory: Path = config.RESULTS_DIR) -> dict[str, Path]:
        paths = {
            "requests": save_csv(self.records(), "stress_requests", self.run_id, directory),
            "levels": save_csv(self.summaries(), "stress_levels", self.run_id, directory),
            "memory": save_csv(self.memory(), "stress_memory", self.run_id, directory),
        }
        meta = {"run_id": self.run_id, "config": asdict(self.cfg), "environment": self.env,
                "status": self.status, "breaking_point": self.breaking_point, "recovery": self.recovery,
                "message": self.message}
        meta_path = directory / f"stress_meta_{self.run_id}.json"
        meta_path.write_text(json.dumps(meta, indent=2, default=str))
        paths["meta"] = meta_path
        return paths

    # ---------------------------------------------------------------- internals
    def _log(self, msg: str) -> None:
        line = f"{dt.datetime.now().strftime('%H:%M:%S')}  {msg}"
        with self._lock:
            self._logs.append(line)
        log.info("[%s] %s", self.run_id, msg)

    def _session(self) -> requests.Session:
        s = getattr(self._local, "session", None)
        if s is None:
            s = requests.Session()
            self._local.session = s
        return s

    def _one_request(self, level_idx: int, conc: int, i: int, payload: dict | None, invalid: bool, phase: str) -> None:
        if self._stop.is_set() and phase == "ramp":
            return
        url = self.cfg.base_url + self.cfg.endpoint
        t_wall = time.time()
        t0 = time.perf_counter()
        status, error = None, ""
        try:
            if self.cfg.endpoint == "/health":
                resp = self._session().get(url, timeout=self.cfg.timeout_s)
            else:
                resp = self._session().post(url, json=payload, timeout=self.cfg.timeout_s)
            status = resp.status_code
        except requests.Timeout:
            error = "timeout"
        except requests.ConnectionError as exc:
            error = f"connection_error: {type(exc).__name__}"
        except requests.RequestException as exc:
            error = f"request_error: {type(exc).__name__}"
        latency = (time.perf_counter() - t0) * 1000

        if status == 200 and not invalid:
            outcome = "ok"
        elif status == 422 and invalid:
            outcome = "rejected_as_expected"
        else:
            outcome = "error"
            error = error or f"unexpected_status_{status}"
        rec = {
            "run_id": self.run_id, "phase": phase, "timestamp": t_wall, "level_index": level_idx,
            "concurrency": conc, "request_index": i, "endpoint": self.cfg.endpoint,
            "payload_kind": "invalid" if invalid else "valid", "status_code": status,
            "outcome": outcome, "latency_ms": latency, "error": error,
        }
        with self._lock:
            self._records.append(rec)

    def _sample_memory(self, stop: threading.Event) -> None:
        url = self.cfg.base_url + "/metrics"
        session = requests.Session()
        while not stop.is_set():
            row = {"run_id": self.run_id, "timestamp": time.time(), "level": self.current_level,
                   "server_rss_mb": np.nan, "server_cpu_percent": np.nan,
                   "client_rss_mb": psutil.Process().memory_info().rss / 2**20}
            try:
                m = session.get(url, timeout=1.0).json()
                row["server_rss_mb"], row["server_cpu_percent"] = m["rss_mb"], m["cpu_percent"]
            except (requests.RequestException, ValueError, KeyError):
                pass
            with self._lock:
                self._memory.append(row)
            stop.wait(0.5)

    def _run_level(self, level_idx: int, conc: int, n: int, phase: str) -> dict[str, Any]:
        rng = np.random.default_rng(self.cfg.seed + level_idx)
        valid = synthetic_profiles(n, self.cfg.seed + level_idx)
        invalid_mask = rng.random(n) < self.cfg.invalid_fraction
        before = len(self._records)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc, thread_name_prefix="load") as pool:
            for i in range(n):
                inv = bool(invalid_mask[i])
                payload = INVALID_PAYLOADS[i % len(INVALID_PAYLOADS)] if inv else valid[i]
                pool.submit(self._one_request, level_idx, conc, i, payload, inv, phase)
        wall = time.perf_counter() - t0
        with self._lock:
            recs = pd.DataFrame(self._records[before:])
            mem = [m["server_rss_mb"] for m in self._memory if m["level"] == conc]
        if recs.empty:
            return {}
        lat = recs["latency_ms"].to_numpy()  # all attempts, timeouts included (no survivor bias)
        n_err = int((recs["outcome"] == "error").sum())
        summary = {
            "run_id": self.run_id, "phase": phase, "level_index": level_idx, "concurrency": conc,
            "endpoint": self.cfg.endpoint, "n_requests": len(recs),
            "n_ok": int((recs["outcome"] == "ok").sum()),
            "n_rejected_as_expected": int((recs["outcome"] == "rejected_as_expected").sum()),
            "n_errors": n_err, "n_timeouts": int((recs["error"] == "timeout").sum()),
            "error_rate": n_err / len(recs), "wall_s": wall,
            "throughput_rps": int(recs["status_code"].notna().sum()) / wall if wall > 0 else float("nan"),
            **describe(lat),
            "server_rss_mb_max": float(np.nanmax(mem)) if mem and not np.all(np.isnan(mem)) else float("nan"),
        }
        reasons = []
        if summary["error_rate"] > self.cfg.slo_error_rate:
            reasons.append(f"error rate {summary['error_rate']:.1%} > {self.cfg.slo_error_rate:.1%}")
        if not np.isnan(summary["p95_ms"]) and summary["p95_ms"] > self.cfg.slo_p95_ms:
            reasons.append(f"P95 {summary['p95_ms']:.1f} ms > {self.cfg.slo_p95_ms:.0f} ms")
        summary["slo_breached"] = bool(reasons)
        summary["breach_reason"] = "; ".join(reasons)
        with self._lock:
            self._summaries.append(summary)
        return summary

    def _run(self) -> None:
        mem_stop = threading.Event()
        sampler = threading.Thread(target=self._sample_memory, args=(mem_stop,), daemon=True)
        try:
            try:
                requests.get(self.cfg.base_url + "/health", timeout=2).raise_for_status()
            except requests.RequestException as exc:
                raise RuntimeError(f"API not reachable at {self.cfg.base_url} ({type(exc).__name__}). "
                                   "Start it first.") from exc
            sampler.start()
            self._log(f"Run {self.run_id}: endpoint {self.cfg.endpoint}, levels {list(self.cfg.levels)}, "
                      f"{self.cfg.requests_per_level} requests/level, SLO P95 ≤ {self.cfg.slo_p95_ms:.0f} ms, "
                      f"errors ≤ {self.cfg.slo_error_rate:.1%}")
            for idx, conc in enumerate(self.cfg.levels):
                if self._stop.is_set():
                    break
                self.current_level = conc
                self._log(f"Level {idx + 1}/{len(self.cfg.levels)}: concurrency {conc}")
                s = self._run_level(idx, conc, self.cfg.requests_per_level, "ramp")
                if not s:
                    break
                self._log(f"  → {s['throughput_rps']:.0f} req/s, mean {s['mean_ms']:.1f} ms, "
                          f"P95 {s['p95_ms']:.1f} ms, errors {s['n_errors']}"
                          + (f"  ⚠ SLO breached: {s['breach_reason']}" if s["slo_breached"] else ""))
                if s["slo_breached"] and self.breaking_point is None:
                    self.breaking_point = {"concurrency": conc, "reason": s["breach_reason"]}
                    if self.cfg.stop_on_break:
                        self._log("Breaking point reached; stopping ramp")
                        break
            if self.cfg.recovery_requests and not self._stop.is_set():
                self.current_level = 1
                self._log(f"Recovery check: {self.cfg.recovery_requests} requests at concurrency 1")
                r = self._run_level(len(self.cfg.levels), 1, self.cfg.recovery_requests, "recovery")
                self.recovery = {"recovered": bool(r) and not r["slo_breached"],
                                 "p95_ms": r.get("p95_ms"), "errors": r.get("n_errors")}
                self._log(f"  → recovery {'OK' if self.recovery['recovered'] else 'FAILED'} "
                          f"(P95 {r.get('p95_ms', float('nan')):.1f} ms, errors {r.get('n_errors')})")
            tested = [c for c in self.cfg.levels if c in set(self.summaries().get("concurrency", []))]
            if self.breaking_point:
                self.message = (f"Breaking point at concurrency {self.breaking_point['concurrency']} "
                                f"({self.breaking_point['reason']}).")
            else:
                self.message = (f"No breaking point reached within the tested range "
                                f"(concurrency up to {max(tested) if tested else 0}).")
            self.status = "stopped" if self._stop.is_set() else "finished"
            self._log(self.message)
        except Exception as exc:  # noqa: BLE001 - report any failure to the UI
            self.status = "failed"
            self.message = str(exc)
            self._log(f"FAILED: {exc}")
            log.exception("Stress run failed")
        finally:
            mem_stop.set()
