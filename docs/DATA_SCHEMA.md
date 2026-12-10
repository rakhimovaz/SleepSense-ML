# Data schema and data flow

SleepSense has **no database**. This is a deliberate choice: the MVP stores no personal data, and every dataset it
reads is a read-only, versioned file. The "schema" is therefore three contracts.

## 1. Prediction input (one record = one person, 2014 values)
Source of truth: `src/sleepsense/schema.py`. Order is the model's `feature_names_in_` (checked at start-up).

| # | Column | Type | Allowed values / range | Meaning (Dryad codebook) | Missing allowed |
|---|---|---|---|---|---|
| 1 | `gender` | int64, categorical | 1, 2 | 1 = male, 2 = female | no |
| 2 | `2014Age` | float64 | 41-74 (training range) | age in 2014, years | no |
| 3 | `2014BMI` | float64 | 10-60 | BMI (kg/m², inferred) | no |
| 4 | `2014SBP` | float64 | 60-260, > DBP | systolic BP (mmHg, inferred) | no |
| 5 | `2014DBP` | float64 | 30-160 | diastolic BP (mmHg, inferred) | no |
| 6 | `2014FPG` | float64 | 28-500 | fasting plasma glucose (mg/dL, inferred) | yes → training median 96 |
| 7 | `2014HbA1c` | float64 | 2.3-15 | HbA1c (%, inferred) | yes → training median 5.6 |
| 8 | `2014smoking` | int64, cat. | 1, 2 | 1 = present, 2 = absent | no |
| 9 | `2014EX` | int64, cat. | 1, 2 | exercise habit: 1 = present, 2 = absent | no |
| 10 | `2014PA` | int64, cat. | 1, 2 | physical-activity habit: 1 = present, 2 = absent | no |
| 11 | `2014meals` | int64, cat. | 1, 2 | meals close to bedtime: 1 = present, 2 = absent | no |
| 12 | `2014DF` | int64, cat. | 1, 2, 3 | drinking frequency: 1 = every day, 2 = sometimes, 3 = rarely (cannot drink) | no |
| 13 | `2014AI` | int64, cat. | 1-4 | alcohol/day: 1 = <1, 2 = 1-2, 3 = 2-3, 4 = ≥3 glasses | no |

* Category codes = the fitted `OneHotEncoder.categories_` (verified by `tests/test_model.py`).
* Meanings come from the Dryad usage notes (https://doi.org/10.5061/dryad.31zcrjdjn). Units are **not** stated
  there. Shown units are inferred and agree with the medians stored in the model.
* Plausibility bounds (except age) are engineering limits set by the team, widened where needed so that every value
  observed in training is accepted. Values that pass these bounds but fall outside the observed training range in
  `models/input_schema.json` (exported in notebook step 42.1) are accepted with an "extrapolating" warning.

**Target** `2015NRS`: code 1 → class 0 (NRS absent), code 2 → class 1 (NRS present). Notebook step 31 documents this mapping against Dryad; the exported metadata flag `target_mapping_verified` is still `false`.

## 2. Prediction output (`POST /predict` → 200)
| Field | Type | Meaning |
|---|---|---|
| `predicted_class` | int (0/1) | 1 if model score > 0.5 (identical to `LogisticRegression.predict`) |
| `class_name`, `class_short` | str | human-readable class |
| `model_score` | float (0,1) | `predict_proba[:,1]`, uncalibrated |
| `decision_threshold` | float | 0.5 |
| `logit` | float | log-odds |
| `inference_latency_ms` | float | server-side model time |
| `warnings` | list[str] | e.g. imputed optional values |
| `disclaimer` | str | research-only notice |

Errors: 422 `{"error":"invalid_input","fields":{column: message}}`, 503 model unavailable, 500 internal error (logged, no stack trace returned).

## 3. Telemetry records (`results/`)
**stress_requests_<run>.csv**: one row per HTTP request. Primary key: (`run_id`, `phase`, `level_index`, `request_index`).

| Column | Description |
|---|---|
| run_id | experiment run identifier (FK to stress_meta_<run>.json) |
| phase | `ramp` or `recovery` |
| timestamp | Unix epoch seconds at send time |
| level_index, concurrency | load level (FK to stress_levels) |
| request_index | index within the level |
| endpoint | `/predict` or `/health` |
| payload_kind | `valid` or `invalid` (injected fault) |
| status_code | HTTP status (empty if no response) |
| outcome | `ok`, `rejected_as_expected`, `error` |
| latency_ms | client-measured send→response time, timeouts included |
| error | `timeout`, `connection_error: …`, `unexpected_status_…`, or empty |

**stress_levels_<run>.csv**: one row per (run_id, phase, level_index): counts, error rate, wall time, throughput,
mean/SD/P50/P95/P99/max latency, peak server RSS, `slo_breached`, `breach_reason`.
**stress_memory_<run>.csv**: server RSS / CPU and client RSS sampled every 0.5 s (key: run_id, timestamp).
**benchmark_raw / E1_benchmark_raw**: one row per timed model call (run_id, batch_size, repeat).
**stress_meta_<run>.json / environment.json**: configuration, hardware/software environment, breaking point, recovery.

Relationships: run (meta JSON) 1─* levels 1─* requests. Memory samples join on run_id and timestamp.

**Scaling (×100 data):** the model is O(d) per request with d = 23 and constant memory (5 KB model), so larger
populations do not change per-request cost. Telemetry grows linearly (about 150 bytes per request). At 100× volume,
CSVs should move to Parquet or a time-series store (e.g. SQLite/DuckDB keyed by run_id), and the API should scale
horizontally with more uvicorn workers or instances, because the service is stateless.

## 4. Research results (`data/research/`)
Read-only CSV exports. See `data/research/PROVENANCE.md` for the origin of every file and
`src/sleepsense/research_data.py:EXPECTED_COLUMNS` for the enforced columns.

## Data flow
```
User form / JSON ─► validate_input() ─► to_frame() [13 cols, training order, dtypes]
   ─► Pipeline: SimpleImputer → StandardScaler | SimpleImputer → OneHotEncoder → LogisticRegression
   ─► score, class ─► explain() (exact log-odds split) ─► UI / JSON
Load generator ─► HTTP ─► same path ─► per-request telemetry ─► results/*.csv
```
