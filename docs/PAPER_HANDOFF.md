# Hand-off for the IEEE paper (for Fotima)

Every number below is copied from `results/paper-20261210-042509-10ad/` (raw CSVs + `REPORT_*.md`) or from
`data/research/*.csv`. If the benchmark is re-run, update the numbers from the new report. Do not mix runs.

## Methodology inputs
**System architecture (Fig.):** `docs/architecture.svg`. **Request flow / flowchart (Fig.):** `docs/request_flow.svg`.
**Algorithms:** use Algorithms 1-3 in `docs/ARCHITECTURE.md` (inputs, outputs, complexity) in `algorithm` environments.
**Deployment:** single local machine. Streamlit UI (port 8501) and FastAPI/uvicorn service (port 8765, one worker).
The exported scikit-learn pipeline is loaded unchanged and its compatibility is verified at start-up.
**Testbed table:** `docs/ENVIRONMENT.md`.

**Metric definitions**
- Latency $L_i$: client-side time from request send to full response (`time.perf_counter`), timeouts included.
- Mean $\bar L$, standard deviation across repeats, percentile $P_{95}$ = 95th percentile of $\{L_i\}$ in a level.
- Throughput $X = n_{\text{completed}} / T_{\text{wall}}$ (requests/s) per level.
- Error rate $E = n_{\text{error}} / n$, where errors = timeouts, connection errors, 5xx or unexpected status. Injected malformed requests that receive HTTP 422 are counted as *correct rejections*, not errors.
- Memory: resident set size (RSS) of the API process, sampled every 0.5 s through `/metrics` (psutil).
- SLO: $P_{95} \le 250$ ms and $E \le 1\%$. **Breaking point** = smallest concurrency whose level violates the SLO.
- ML metrics: precision, recall (sensitivity), specificity, F1, ROC-AUC, average precision (AP).

**RQ → metric → experiment → baseline**
| RQ | Metric | Experiment | Baseline |
|---|---|---|---|
| RQ1 prediction | ROC-AUC, AP, recall, precision, F1 | Held-out test (n = 9,897) + 5-fold CV + bootstrap CI | Majority-class classifier |
| RQ2 explanation | mean \|SHAP\|, coefficients | LinearExplainer on 500 test rows | Uniform importance |
| RQ3 engineering | mean/P95 latency, throughput, RSS, error rate | E1-E5 (`benchmarks/run_all.py`) | `/health` endpoint on same server (no validation/model) |

## Results (measured)
**E1, model inference in-process, n = 30 runs per batch size** (mean ± SD):
batch 1: 2.72 ± 0.15 ms (P95 3.07 ms) · batch 1000: 3.20 ± 0.16 ms, i.e. ≈ 313,600 rows/s · peak traced Python allocation 0.56 MB at batch 1000.
Process RSS ≈ 191-193 MB, almost all of it from the Python/scikit-learn runtime. The model file is 4,954 bytes.

**E2 vs E3, end-to-end HTTP, 5 repeats × 300 requests per level** (mean across repeats ± SD):
| Concurrency | /predict mean (ms) | /predict P95 (ms) | /predict throughput (req/s) | /health P95 (ms) | /health throughput (req/s) |
|---|---|---|---|---|---|
| 1 | 5.33 ± 0.17 | 5.67 ± 0.25 | 187 ± 6 | 1.15 | 990 |
| 8 | 35.78 ± 1.01 | 43.22 ± 1.51 | 222 ± 6 | 5.87 | 1,978 |
| 32 | 135.16 ± 0.65 | 167.62 ± 14.78 | 231 ± 1 | 23.80 | 1,967 |
| 64 | 263.89 ± 0.86 | **355.09 ± 18.19** | 232 ± 1 | 30.30 | 1,866 |
| 256 | 978.09 ± 22.91 | 1,171.55 ± 30.67 | 232 ± 2 | 31.08 | 1,858 |

- Errors: **0 of 13,500** `/predict` requests and 0 of 13,500 `/health` requests (concurrency 1-256).
- **Breaking point:** concurrency **64** in 5/5 repeats (P95 345-388 ms > 250 ms). `/health` did not reach the SLO limit within the tested range (≤ 256).
- **Recovery:** after each ramp, 50 requests at concurrency 1 met the SLO in 5/5 repeats.
- Server RSS stayed between 142 and 203 MB, with no growth with load (stateless service).

**E4, fault injection** (20% malformed payloads, concurrency 8, 500 requests): 388 OK, 112 rejected with 422, **0 errors**,
P95 40.4 ms. Recovery P95 5.4 ms.

**E5, timeout sensitivity** (concurrency 32, 300 requests): client timeout 0.05 s and 0.10 s → 99.7% timeouts.
0.25 s and 1.0 s → 0% errors (P95 173 ms). With 0.05 s the recovery probe still failed 15/20 requests: the server keeps
processing requests the client has abandoned, so recovery lags (see Discussion).

**ML results (from `data/research/`):** LR test ROC-AUC 0.583 (bootstrap 95% CI 0.568-0.600), AP 0.157, recall 0.577,
precision 0.152, specificity 0.549, F1 0.240. Majority baseline: accuracy 0.877, recall 0, ROC-AUC 0.500, AP 0.123.
5-fold CV ROC-AUC: LR 0.575 ± 0.006, XGBoost 0.562 ± 0.007, RF 0.536 ± 0.007.

## Discussion points (interpretation, not results)
- Throughput saturates at ≈ 230 req/s from concurrency ≈ 32. After that, latency grows linearly with concurrency.
  This is the queueing regime, and Little's law holds: at c = 64, $X\bar L$ = 232 × 0.264 s ≈ 61 ≈ 64 clients in the system.
- The `/health` baseline saturates around 1,900-2,000 req/s, so validation + DataFrame construction + model inference
  cost about 4.3 ms per request (5.33 vs 1.00 ms at c = 1). The bare model call is ≈ 2.7 ms (E1), so pandas/scikit-learn fixed
  overhead dominates, not the 23-feature dot product.
- Likely bottleneck: one uvicorn worker plus the GIL, so model calls are serialised. Mitigations: multiple workers or processes,
  a NumPy-only scoring path, or batching.
- Threats to validity: client and server on one machine (CPU contention), loopback network (no real network latency),
  synthetic inputs, one hardware platform, test-set reuse during ML exploration, uncalibrated scores.

## Scope boundaries (features not in the MVP)
No user accounts or persistence; no calibrated risk; no clinical validation; no mobile app. The public Streamlit
Community Cloud site is a demonstration host only; all performance numbers in the paper come from the local run.
The SHAP beeswarm and waterfall are the notebook's own exported figures (data/research/figures/).
