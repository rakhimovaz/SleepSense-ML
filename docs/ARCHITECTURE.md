# Architecture

Vector diagrams: [architecture.svg](architecture.svg) (components and deployment) · [request_flow.svg](request_flow.svg) (runtime path).
For LaTeX, convert to PDF: `rsvg-convert -f pdf -o architecture.pdf architecture.svg`, or open the SVG in Inkscape and save as PDF.

## Components
```mermaid
flowchart LR
  B[Browser] -->|HTTP :8501| UI[Streamlit UI<br/>app/main.py + views]
  UI -->|in-process| CORE
  LG[Load generator<br/>perf.StressRunner] -->|HTTP :8765| API[FastAPI service<br/>sleepsense.api]
  API --> CORE
  subgraph CORE[src/sleepsense]
    V[validation] --> I[inference.ModelService]
    I --> E[explain]
    S[schema] -.-> V
    R[research_data]
  end
  I --> M[(models/*.joblib)]
  R --> D[(data/research/*.csv)]
  LG --> T[(results/*.csv)]
```

## Design decisions (for the defence)
| Decision | Why | Alternative rejected |
|---|---|---|
| Python end to end | Loads the exported scikit-learn pipeline unchanged, so preprocessing cannot drift | ONNX / JS front end: conversion risk, more work |
| Streamlit UI | Interactive scientific UI in pure Python, fast to build, custom CSS for the brand | React SPA: separate build chain, out of scope for the deadline |
| FastAPI service | Same code path over HTTP, so it can be stress-tested like a real service. Automatic JSON parsing | Testing Streamlit directly: its websocket protocol is not a request/response API |
| No database | No personal data is stored. Research results are immutable files | SQL DB: adds an attack surface and personal-data duties with no MVP benefit |
| Singleton `ModelService` (`lru_cache`) | Load the 5 KB model once, check compatibility at start-up | Load per request: wastes I/O |
| Validation as a pure module | One rule set for UI and API, unit-testable | Pydantic-only: would duplicate rules from the UI |
| Fail-fast compatibility checks | Feature order, classes and encoder categories are verified when the model loads | Silent mismatch, the classic ML deployment bug |
| Thread-pool load generator, fixed seed and request count per level | Reproducible workload with stepped concurrency | Duration-based tests: request counts vary between runs |

Patterns used: **Singleton** (model service), **Facade** (`ModelService.predict` hides validation + pipeline),
**Strategy-like presets** (stress workload presets), **Repository** (`research_data.load` with schema checks).

## Algorithm 1: Validated prediction (`ModelService.predict`)
```
Input : payload P (mapping of field → value), fitted pipeline Π, schema S (13 FeatureSpec),
        observed training ranges R (models/input_schema.json)
Output: (ŷ, p̂, z, warnings) or ValidationError(field → message)
1  E ← ∅
2  for f in keys(P) \ S: E[f] ← "unknown field"
3  for each spec s in S (training order):
4      v ← P[s.name]
5      if blank(v): if s.required: E[s] ← "required" else x[s] ← NaN
6      elif s numeric: x[s] ← float(v); check finite and s.min ≤ x[s] ≤ s.max
7      else: x[s] ← int(v); check x[s] ∈ s.choices
8  if SBP ≤ DBP: E[SBP] ← "must exceed DBP"
9  if E ≠ ∅: raise ValidationError(E)
10 W ← {"f not provided: median imputed" : x[f] = NaN}
11 for each numeric f with R[f] = (lo, hi): if x[f] ∉ [lo, hi]: W ← W ∪ {"f outside training range: extrapolating"}
12 X ← one-row frame(x) with training column order and dtypes
13 p̂ ← Π.predict_proba(X)[1]        ▷ impute → scale / one-hot → σ(wᵀφ(x)+b)
14 ŷ ← 1[p̂ > 0.5];  z ← log(p̂/(1−p̂))
15 return (ŷ, p̂, z, W)
```
Lines 1-11 are `validation.validate_input`; values that pass the plausibility bounds (line 6) but lie outside the
observed training range (line 11) are accepted with a warning, not rejected. Covered by
`tests/test_final_package.py::test_value_outside_training_range_warns_but_is_accepted`.
Complexity: O(m + d) time and space per request (m = 13 inputs, d = 23 transformed features), i.e. constant.
The model is 4,954 bytes. Benchmark throughput is dominated by fixed pandas/scikit-learn overhead, not arithmetic.

## Algorithm 2: Exact linear explanation (`explain.explain`)
```
Input : x (validated), weights w ∈ ℝ²³, bias b, reference r (training means; modal categories)
Output: contributions c_f for each original feature f, with  b + wᵀφ(r) + Σ_f c_f = logit(x)
1  φx ← φ(x); φr ← φ(r)
2  for each original feature f: c_f ← Σ_{j∈cols(f)} w_j (φx_j − φr_j)
3  return sort_by_|c|(c), b + wᵀφr, b + wᵀφx
```
O(d). Exactness is asserted in `tests/test_model.py::test_explanation_sums_exactly_to_model_logit`.

## Algorithm 3: Stepped stress test with breaking point (`perf.StressRunner`)
```
Input : levels L = (c₁ < … < c_k), N requests per level, SLO (P95_max, err_max), timeout τ, fault rate ρ, seed s
Output: per-request records R, per-level summaries S, breaking point c* or ⊥, recovery flag
1  assert GET /health = 200
2  start memory sampler (GET /metrics every 0.5 s)
3  for i, c in enumerate(L):
4      W ← N synthetic profiles(seed s+i); mark ⌊ρN⌋ as malformed
5      run W on a pool of c threads; for each request record (t, status, latency, outcome)
6      S_i ← {mean, SD, P50, P95, P99, throughput = completed / wall, error rate, peak RSS}
7      if S_i.P95 > P95_max or S_i.err > err_max: c* ← c (first one); optionally stop
8  run 50 requests at c = 1 → recovered ← SLO met
9  return R, S, c*, recovered
```
Cost O(Σ N) requests. Each request is recorded once, under a lock, and memory is O(Σ N) records.

## Error handling matrix
| Fault | Where | Result |
|---|---|---|
| Missing/invalid field | validation | UI field messages / HTTP 422 with per-field errors |
| Malformed JSON | FastAPI | HTTP 422 |
| Model file missing / corrupt / incompatible | `ModelService.__init__` | `ModelLoadError`: UI error box, API 503, logged |
| Unexpected exception | API | HTTP 500 `internal_error`, stack trace in `logs/sleepsense.log` only |
| Research CSV missing / wrong columns | `research_data.load` | Clear message on that page, other pages keep working |
| API not running | stress runner | status `failed` with "not reachable" message |
| Timeout / connection loss | stress runner | recorded as `error` rows, never crashes, counted in error rate |
