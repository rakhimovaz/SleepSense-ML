<div align="center">

# 🌙 SleepSense

### The Science of a Better Night

**Machine Learning-Based Prediction of Non-Restorative Sleep in Middle-Aged and Older Adults Using Lifestyle and Health Data**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

[**Live Demo**](https://sleepsense.streamlit.app) · [**Research Paper Source**](paper/main.tex) · [**Presentation**](presentation/SRC_Presentation_230104_230108_230268.pdf) · [**ML Notebook**](notebooks/SleepSense_ML-Experiments.ipynb)

Central Asian University · Scientific Research and Communication (4-SRC-10-804) · 2026

</div>

[![SleepSense homepage](docs/screenshots/home.jpg)](https://sleepsense.streamlit.app)

> **Research and education only.** SleepSense is a research prototype, not a medical device. It does not diagnose, screen or treat any condition. Model scores are uncalibrated and are not individual clinical risk estimates.

## 1. Research overview

Non-restorative sleep (NRS) means waking up unrefreshed. SleepSense investigates whether 13 demographic, health and lifestyle variables from Japanese routine health check-ups in 2014 can predict self-reported NRS in 2015.

The study compares a majority baseline, Logistic Regression, Random Forest and XGBoost. The selected model is a regularised, class-balanced logistic regression. The application serves the trained model, explains its outputs, presents research findings and provides automated benchmarking and stress testing with raw telemetry.

### Key results

| Metric | Reported value |
|---|---:|
| Participants | 49,483 |
| Age range | 41–74 years |
| Input features | 13 |
| Test samples | 9,897 |
| ROC-AUC | 0.583 |
| ROC-AUC 95% CI | 0.568–0.600 |
| Majority baseline ROC-AUC | 0.500 |
| Recall | 57.7% |
| Precision | 15.2% |
| Decision threshold | 0.50 |

The results indicate modest discrimination. At the deployed threshold, logistic regression detects more NRS cases than the majority baseline, but produces many false positives. The model is not suitable for individual clinical decisions.


## Application screenshots

Actual screenshots from the SleepSense application. Prediction examples are synthetic; live stress-test measurements are environment-specific.

### Sleep Assessment — example prediction and contributing features

![Sleep Assessment — example prediction and contributing features](docs/screenshots/prediction.jpg)

### Research — study overview and reported results

![Research — study overview and reported results](docs/screenshots/research.jpg)

### Professor Demo — model comparison and explainability

![Professor Demo — model comparison and explainability](docs/screenshots/explainability.jpg)

### Engineering demo — live stress-test results

![Engineering demo — live stress-test results](docs/screenshots/stress-testing.jpg)


## 2. Interactive application

**[Open SleepSense](https://sleepsense.streamlit.app)** — deployed on Streamlit Community Cloud with Python 3.12.

The night-sky interface uses violet and cyan gradients, glass cards and sticky navigation. It includes five main sections:

| Section | Purpose |
|---|---|
| Home | Introduction and research context |
| Sleep Assessment | Three guided steps for exploring model predictions |
| Research | Dataset, model evaluation, SHAP, methodology, limitations and references |
| Engineering | Architecture, API, benchmarks, stress testing and telemetry |
| About Us | Research team and project information |

Professor Demo Mode is linked in the sidebar and footer. It guides the audience through the research problem, synthetic profile, prediction, explanation, model comparison, stress test and telemetry. CSS animations respect reduced-motion preferences. The model constellation visualises the 13 inputs feeding a single logistic-regression output, with line widths based on exported grouped SHAP values; it has no hidden layers.

### ML artifacts

The deployed model, metadata, input schema, result CSVs and notebook figures are synchronised from the final `SleepSense_ML_Experiments-4` package without retraining. See [artifact provenance](data/research/PROVENANCE.md). The deployed threshold is 0.50; the training-CV F1-optimal threshold of 0.49 is displayed for comparison but is not used for inference.

## 3. System architecture

![SleepSense system architecture](docs/architecture.svg)

| Layer | Code | Responsibility |
|---|---|---|
| Presentation | `app/main.py`, `app/views/`, `app/ui/` | Streamlit UI, charts and demo mode |
| Service | `src/sleepsense/api.py` | FastAPI endpoints `/predict`, `/health`, `/metrics` |
| Core | `src/sleepsense/{schema,validation,inference,explain}.py` | Input validation, model loading, prediction and explanation |
| Data access | `src/sleepsense/research_data.py` | Read-only research CSV loaders |
| Performance | `src/sleepsense/perf.py`, `benchmarks/run_all.py` | Benchmarks, stepped stress tests and telemetry |
| Artifacts | `models/`, `data/research/`, `results/` | Model, research results and measured telemetry |

See [architecture documentation](docs/ARCHITECTURE.md) and [data schema](docs/DATA_SCHEMA.md).

## 4. Getting started

### Prerequisites

- Python 3.12 or 3.13 (developed on 3.13.5; the reported test suite also passes on 3.12).
- Approximately 600 MB free disk space for the virtual environment.
- macOS, Linux or Windows. No internet is needed at runtime after installation.
- Python 3.14+ is unsupported because the pinned scikit-learn 1.6.1 has no compatible wheels.

### Installation

```bash
git clone https://github.com/rakhimovaz/SleepSense-ML.git
cd SleepSense-ML
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`. For exact dependency versions, use `pip install -r requirements-lock.txt` instead.

### Run the application

From the repository root with the virtual environment active:

```bash
streamlit run app/main.py
```

Open http://localhost:8501. Engineering → API provides a **Start API** button. Alternatively, start the service independently:

```bash
python -m uvicorn sleepsense.api:app --app-dir src --port 8765
```

Example request using a synthetic profile:

```bash
curl -X POST http://localhost:8765/predict \
  -H 'Content-Type: application/json' \
  -d '{"gender":2,"2014Age":58,"2014BMI":22.4,"2014SBP":124,"2014DBP":78,"2014FPG":94,"2014HbA1c":5.5,"2014smoking":2,"2014EX":1,"2014PA":2,"2014meals":1,"2014DF":2,"2014AI":1}'
```

### Streamlit Community Cloud deployment

Use branch `main`, entrypoint `app/main.py`, root `requirements.txt` and Python 3.12 in Advanced settings. Do not deploy on Python 3.14+ or upgrade scikit-learn simply to support a newer Python: the saved model requires compatibility with version 1.6.1. An incompatible dependency installation may surface as a missing Plotly import. The existing deployment notes indicate that changing Python versions requires deleting and redeploying the app, selecting the same subdomain and restoring any secrets.

## 5. Testing and reproducibility

```bash
python -m pytest
```

The project reports 134 tests covering model compatibility, prediction consistency, exact explanations, input validation, HTTP 200/422 behaviour, research-file integrity and live stress-runner behaviour including fault injection, timeouts and unreachable servers. `tests/test_final_package.py` checks model SHA-256, metadata, threshold, schema and consistency of exported metrics, confusion matrices, bootstrap confidence intervals, threshold tables, subgroup results and SHAP.

## 6. Engineering benchmarks and stress testing

```bash
python -m benchmarks.run_all
python -m benchmarks.run_all --quick
```

The full evaluation took approximately 1.5 minutes of measurements on the team Apple M2 laptop; the quick run took under one minute. The first API startup after a fresh installation took approximately seven minutes in the reported environment; subsequent starts took seconds. Warm up the environment before a live demonstration.

The harness writes `results/paper-<timestamp>/` containing environment JSON, per-request CSVs, aggregated tables, PDF/SVG figures and Markdown reports.

| Experiment | Description |
|---|---|
| E1 | Model inference benchmark |
| E2 | `/predict` ramp up to 256 concurrent clients, five repeats |
| E3 | `/health` baseline ramp |
| E4 | Fault injection |
| E5 | Timeout sensitivity |

Local benchmark results are environment-specific and are not directly comparable with live measurements on Streamlit Community Cloud.

## 7. Repository structure

```text
SleepSense-ML/
├── app/                # Streamlit application
├── src/sleepsense/      # Core ML inference and API package
├── models/             # Trained pipeline and metadata
├── data/research/       # Exported research results and provenance
├── notebooks/          # ML experiments
├── paper/              # IEEE LaTeX source, references and figures
├── presentation/       # Final defense presentation
├── benchmarks/         # Automated performance evaluation
├── tests/              # Automated test suite
├── results/            # Telemetry, reports and figures
├── docs/               # Architecture, schema and supporting documentation
├── AUTHORS.md
├── LICENSE
├── requirements.txt
├── requirements-lock.txt
├── pytest.ini
└── README.md
```

## 8. Research deliverables

| Deliverable | Link |
|---|---|
| Research paper — LaTeX source | [main.tex](paper/main.tex) |
| Overleaf project | [ZIP archive](paper/SleepSense_Paper_Overleaf.zip) |
| Final presentation | [PDF](presentation/SRC_Presentation_230104_230108_230268.pdf) |
| Editable presentation | [PowerPoint](presentation/SRC_Presentation_SleepSense.pptx) |
| ML experiments | [Jupyter Notebook](notebooks/SleepSense_ML-Experiments.ipynb) |
| Live application | [SleepSense](https://sleepsense.streamlit.app) |
| Dataset | [Dryad](https://doi.org/10.5061/dryad.31zcrjdjn) |

## 9. Known limitations

- Modest predictive performance (ROC-AUC approximately 0.58; precision approximately 15% at 58% recall).
- Model scores are uncalibrated due to balanced class weights. The deployed threshold is fixed at 0.50.
- Recall and specificity differ between men and women at the shared threshold.
- Exported metadata marks the target-label mapping as unverified (`target_mapping_verified: false`), although notebook step 31 documents it.
- The study population consists of Japanese check-up participants aged 41–74. The app rejects ages outside the training range.
- Numeric units displayed in the application are inferred because the dataset codebook does not specify them.
- SHAP beeswarm and waterfall plots are static notebook figures. Individual explanations use exact linear decomposition.
- `dataset_summary.csv` is manually transcribed; other research tables are machine-exported. See [provenance](data/research/PROVENANCE.md).
- Reported local engineering results are from run `paper-20261210-042509-10ad` on an Apple M2 using loopback. Cloud runs measure a shared container and are not comparable.
- The load generator and server share CPU resources; Uvicorn uses a single worker.
- No user accounts or database; inputs are not stored.

## 10. Data and ethics

The participant-level dataset is not included in this repository. It is available through [Dryad (Hidaka et al., 2020)](https://doi.org/10.5061/dryad.31zcrjdjn). The demonstration profile is synthetic, and the application does not store personal data. Associations should not be interpreted as causal effects.

AI assistance is declared in [docs/AI_ASSISTANCE_LOG.md](docs/AI_ASSISTANCE_LOG.md).

## 11. Research team

| Team member | Primary contribution |
|---|---|
| Zuhra Rahimova | Machine learning and model experiments |
| Fotima Rahimova | Research paper and presentation |
| Aziza Hamidova | Application development, integration and testing |

Central Asian University · Scientific Research and Communication · 2026

See [AUTHORS.md](AUTHORS.md) for authorship information.

## 12. License

The code is released under the [MIT License](LICENSE). The dataset retains its own terms on Dryad.

---

<div align="center">

**SleepSense — Understanding sleep, powered by science.**

University research prototype · Not a medical device

</div>
