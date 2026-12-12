# SleepSense: The Science of a Better Night

**Machine Learning-Based Prediction of Non-Restorative Sleep in Middle-Aged and Older Adults Using Lifestyle and Health Data**

Central Asian University · Scientific Research and Communication (4-SRC-10-804) · 2026
Team: Zuhra Rahimova (ML) · Fotima Rahimova (paper & presentation) · Aziza Hamidova (application, integration, testing)

> ⚠️ Research prototype. SleepSense does not diagnose, screen or treat any condition. Model scores are uncalibrated.

## 1. Problem summary
Non-restorative sleep (NRS) means waking up unrefreshed. Using 13 variables from the 2014 Japanese specified health check-up
(age, gender, BMI, blood pressure, fasting glucose, HbA1c and six lifestyle habits), we predict self-reported NRS in 2015.
The selected model is a regularised, class-balanced **logistic regression** (test ROC-AUC 0.583, 95% CI 0.568-0.600; majority baseline 0.500).
This repository is the MVP: a web application that serves the trained model, explains its predictions, shows the
research results, and contains an automated benchmark and stress-testing harness with raw telemetry.

**Live site:** https://sleepsense.streamlit.app (Streamlit Community Cloud, Python 3.12).

### Website
A dark "night sky" interface (starfield, glowing moon, violet/cyan gradients, glass cards, sticky navigation)
with five main sections: **Home**, **Sleep Assessment** (three guided steps), **Research** (data, models, evaluation, SHAP,
methodology, limitations, references), **Engineering** (architecture, API, benchmarks, stress testing, telemetry) and
**About Us**. **Professor Demo Mode** is linked in the sidebar and the page footer. Animations are CSS-only and switch off when the operating system
asks for reduced motion. The "model constellation" (Research → Explainability) draws the 13 inputs feeding the single
logistic-regression output, with line widths taken from the exported grouped SHAP values (there are no hidden layers).

### ML artifacts in use (final package, `SleepSense_ML_Experiments-4`)
The model, metadata, input schema, all result CSVs and the notebook figures are synchronised from the ML team's final
package without retraining; see [data/research/PROVENANCE.md](data/research/PROVENANCE.md). The deployed decision
threshold is **0.50**. The F1-optimal threshold 0.49 (training CV) is shown under Research → Model evaluation but not used.

## 2. Architecture overview
![architecture](docs/architecture.svg)

| Layer | Code | Responsibility |
|---|---|---|
| Presentation | `app/main.py`, `app/views/*`, `app/ui/*` | Streamlit multipage UI, theme, charts, demo mode |
| Service | `src/sleepsense/api.py` | FastAPI HTTP service: `/predict`, `/health`, `/metrics` |
| Domain / core | `src/sleepsense/{schema,validation,inference,explain}.py` | Feature schema, validation, model loading, prediction, explanation |
| Data access | `src/sleepsense/research_data.py` | Read-only loaders for exported research CSVs |
| Performance | `src/sleepsense/perf.py`, `benchmarks/run_all.py` | Inference benchmark, stepped HTTP stress test, telemetry |
| Artifacts | `models/`, `data/research/`, `results/` | Trained pipeline, research results, measured telemetry |

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · data schema: [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md)

## 3. Prerequisites
- Python **3.12 or 3.13** (developed on 3.13.5; the full test suite also passes on 3.12).
  **Python 3.14+ is not supported:** `scikit-learn==1.6.1`, the version the model was trained with, has no wheels for it.
- ~600 MB free disk space for the virtual environment. No internet is needed at run time.
- macOS, Linux or Windows.

## 4. Installation (clean environment)
```bash
git clone <repository-url> sleepsense
cd sleepsense
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact versions: pip install -r requirements-lock.txt
```

## 5. Run
All commands are run from the repository root with the virtual environment active.

```bash
streamlit run app/main.py
```
Open http://localhost:8501. Engineering → API has a **Start API** button that launches the HTTP service.
To start the service on its own:
```bash
python -m uvicorn sleepsense.api:app --app-dir src --port 8765
```
```bash
curl -X POST localhost:8765/predict -H "content-type: application/json" -d '{"gender":2,"2014Age":58,"2014BMI":22.4,"2014SBP":124,"2014DBP":78,"2014FPG":94,"2014HbA1c":5.5,"2014smoking":2,"2014EX":1,"2014PA":2,"2014meals":1,"2014DF":2,"2014AI":1}'
```

### Deploying on Streamlit Community Cloud
- Entrypoint: `app/main.py`, branch `main`. Dependencies are read from the root `requirements.txt`.
- In **Advanced settings**, set **Python 3.12**. Community Cloud cannot read the Python version from the repository.
- Do not deploy on Python 3.14 or newer. `scikit-learn==1.6.1` has no wheels there, so the whole dependency
  install fails and the app crashes with `ModuleNotFoundError: No module named 'plotly'` (the first missing import).
- Do not upgrade `scikit-learn` to make a newer Python work. The model in `models/` was saved with 1.6.1 and must
  be loaded with the same version.
- The Python version cannot be changed in place: delete the app and redeploy it with the same subdomain, then
  choose Python 3.12 in Advanced settings and re-enter any secrets.

## 6. Tests
```bash
python -m pytest
```
134 tests: model loading and compatibility, prediction consistency against the raw pipeline, exactness of explanations,
input validation and invalid inputs, API behaviour (200/422), research-file integrity, a live stress-runner test
(including fault injection, timeouts and an unreachable server), and `tests/test_final_package.py`, which checks the
final ML package: model SHA-256, metadata vs model parameters, threshold 0.50 vs scikit-learn `predict`, input schema,
and internal consistency of the exported metrics, confusion matrices, bootstrap CIs, threshold table, subgroups and SHAP.

## 7. Benchmarks and stress tests (one command)
```bash
python -m benchmarks.run_all          # full evaluation: about 1.5 min of measurements (paper run)
python -m benchmarks.run_all --quick  # smoke run: under 1 min of measurements
```
Timing measured on the team laptop (Apple M2). On the **first run after a fresh install**, starting the API server
(the first import of the scientific libraries) took about 7 minutes before any measurement began; later runs start
within seconds. Run the harness once before a live demo so the environment is warm.
This writes `results/paper-<timestamp>/` with environment JSON, raw per-request CSVs, aggregated tables, PDF/SVG figures
and `REPORT_*.md`. The experiments are E1 model benchmark, E2 `/predict` ramp to 256 concurrent clients × 5 repeats,
E3 `/health` baseline ramp, E4 fault injection and E5 timeout sensitivity.

## 8. Repository structure
```
README.md  AUTHORS.md  LICENSE  requirements.txt  requirements-lock.txt  pytest.ini
app/          Streamlit UI (main.py, views/, ui/)
src/sleepsense/  core package (schema, validation, inference, explain, research_data, perf, api, config)
models/       trained pipeline (.joblib) + metadata (provided by the ML team, unchanged)
data/research/  exported research results (CSV) + PROVENANCE.md
benchmarks/   run_all.py: automated benchmark, stress and diagnostic harness
tests/        pytest suite
results/      raw telemetry, reports, figures (dev_smoke/ = harness development runs)
docs/         architecture & request-flow diagrams, data schema, environment, demo guide, AI-use log, paper hand-off,
              IEEE IMRaD paper PDFs (SleepSense_IEEE_IMRaD*.pdf)
```

## 9. Known limitations
- Modest predictive performance (ROC-AUC ≈ 0.58). Precision is 15% at 58% recall. Not suitable for individual decisions.
- Scores are uncalibrated (balanced class weights). The decision threshold is fixed at 0.50; the experimental 0.49 is not used.
- At the shared threshold, recall and specificity differ between men and women (Research → Model evaluation → Subgroups).
- The exported metadata still marks the target label mapping as unverified (`target_mapping_verified: false`), although notebook step 31 documents it.
- Population: Japanese check-up participants aged 41-74. The app rejects ages outside the training range.
- Units of numeric inputs are not stated in the dataset codebook. Shown units are inferred.
- The SHAP beeswarm and waterfall are shown as the notebook's static figures. Individual explanations in the app use an exact linear decomposition.
- `dataset_summary.csv` is the only research table transcribed by hand; all others are machine-exported (see `data/research/PROVENANCE.md`).
- Reported performance numbers come from one local machine (run `paper-20261210-042509-10ad`, Apple M2, loopback). Engineering → Benchmarks labels them as local; live runs on Streamlit Community Cloud measure a shared container and are not comparable.
- Benchmarks: load generator and server share one CPU, and uvicorn uses a single worker.
- No user accounts or database. Inputs are not stored.

## 10. Data and ethics
The participant-level dataset is **not** included. It is public on Dryad (Hidaka et al., 2020,
https://doi.org/10.5061/dryad.31zcrjdjn). The app stores no personal data, and the demo profile is synthetic.
AI assistance is declared in [docs/AI_ASSISTANCE_LOG.md](docs/AI_ASSISTANCE_LOG.md).

The code is released under the MIT License ([LICENSE](LICENSE)). The dataset keeps its own terms on Dryad.
