# Experimental environment

Captured automatically by `sleepsense.perf.environment_info()` into `results/paper-*/environment.json`
and into every `stress_meta_*.json`. Values for the reported run `paper-20261210-042509-10ad`:

| Item | Value |
|---|---|
| Hardware | Apple M2 (arm64), 8 logical CPUs, 8 GB RAM |
| OS | macOS 26.6.2 (Darwin 25.6.0) |
| Python | 3.13.5 (virtual environment) |
| scikit-learn / numpy / pandas | 1.6.1 / 2.4.6 / 2.2.3 (same versions as model training) |
| FastAPI / uvicorn / Streamlit | 0.115.6 / 0.32.1 / 1.40.2 during the benchmark run (app now pinned to 1.45.1; Streamlit is not on the measured path) |
| requests / psutil | 2.32.3 / 6.1.0 |
| Server | 1 uvicorn worker, FastAPI sync endpoints (thread pool), port 8799 |
| Client | `perf.StressRunner`, Python thread pool, one `requests.Session` per thread |
| Network | loopback 127.0.0.1. Client and server share the same machine |
| Run date (UTC) | 2026-12-09 23:25 |
| Background load | Streamlit app and an idle API instance (port 8765) were running. No other benchmarks |

Workload: synthetic, valid input profiles drawn with a fixed seed (`perf.synthetic_profiles`, seed 42 + repeat),
a fixed number of requests per level (300) and concurrency levels 1, 2, 4, …, 256. There were 5 independent repeats.
Exact package versions of the whole environment: `requirements-lock.txt`.
