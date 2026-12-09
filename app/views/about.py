"""About & Methodology."""
from __future__ import annotations

import base64

import streamlit as st

from sleepsense import config
from sleepsense.schema import ARTICLE_DOI_URL, DATA_SOURCE_URL
from ui import theme

DOCS = config.ROOT_DIR / "docs"

REFERENCES = [
    "T. Hidaka, H. Kasuga, S. Endo, Y. Masuishi, T. Kakamu, A. Takeda, M. Koizumi, and T. Fukushima, "
    "“Are lifestyle pattern changes associated to poor subjective sleep quality?: a cross-sectional study by gender "
    "among the general Japanese population underwent specified medical checkups in 2014 and 2015,” Dryad, dataset, "
    f"2020. [Online]. Available: {DATA_SOURCE_URL}",
    "T. Hidaka et al., BMJ Open article associated with the dataset above, 2020, "
    f"doi: {ARTICLE_DOI_URL.removeprefix('https://doi.org/')}.",
    "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” J. Mach. Learn. Res., vol. 12, pp. 2825–2830, 2011.",
    "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in Proc. NeurIPS, 2017, pp. 4765–4774.",
    "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in Proc. 22nd ACM SIGKDD, 2016, pp. 785–794.",
    "L. Breiman, “Random forests,” Mach. Learn., vol. 45, no. 1, pp. 5–32, 2001.",
    "T. Saito and M. Rehmsmeier, “The precision-recall plot is more informative than the ROC plot when evaluating "
    "binary classifiers on imbalanced datasets,” PLoS ONE, vol. 10, no. 3, e0118432, 2015.",
]


def svg(name: str, height: int | None = None) -> None:
    path = DOCS / name
    if not path.exists():
        st.warning(f"Missing diagram: docs/{name}")
        return
    b64 = base64.b64encode(path.read_bytes()).decode()
    style = f"max-height:{height}px;" if height else ""
    st.markdown(f'<div style="background:#fff;border-radius:16px;padding:10px">'
                f'<img src="data:image/svg+xml;base64,{b64}" style="width:100%;{style}" alt="{name}"/></div>',
                unsafe_allow_html=True)


def render() -> None:
    theme.page_header("About & Methodology", "The research behind SleepSense",
                      "Machine Learning-Based Prediction of Non-Restorative Sleep in Middle-Aged and Older Adults "
                      "Using Lifestyle and Health Data")
    tabs = st.tabs(["Problem & questions", "ML pipeline", "System architecture", "Limitations", "Team", "References"])

    with tabs[0]:
        st.markdown(
            """
#### Research problem
Non-restorative sleep (NRS) is waking up feeling unrefreshed. It is common in middle-aged and older adults and is
linked to poorer health. Routine annual health check-ups already collect body measurements, blood tests and lifestyle
answers. We ask whether these data can flag who is likely to report NRS **one year later**, and how such a model can be
deployed transparently and reliably.

#### Research questions
*(Align the wording with the approved proposal before submission.)*
- **RQ1 (prediction):** Using 13 health and lifestyle variables from 2014, how well can machine-learning models predict
  2015 NRS compared with a majority-class baseline? *Metrics: ROC-AUC, Average Precision, recall, precision, F1.*
- **RQ2 (explanation):** Which variables does the selected model rely on most? *Metric: mean |SHAP|, coefficients.*
- **RQ3 (engineering):** Can the model be served as an interactive web application with low latency, and where is its
  breaking point under load? *Metrics: mean and P95 latency, throughput, memory, error rate.*

#### Objectives
1. Compare Logistic Regression, Random Forest and XGBoost against a majority-class baseline on imbalanced data.
2. Explain the selected model globally (SHAP) and per prediction.
3. Deliver a reproducible, tested web application with automated benchmarking and stress testing.
"""
        )
    with tabs[1]:
        st.markdown(
            """
| Step | What was done (notebook) |
|---|---|
| Data | Dryad health check-up dataset, 49,483 adults aged 41-74, no duplicates |
| Target | 2015NRS: code 1 → class 0 (absent), code 2 → class 1 (present); 12.26% positive |
| Features | 13 variables from 2014: 6 numeric, 7 categorical |
| Split | Stratified 80/20, random_state = 42 (39,586 / 9,897) |
| Preprocessing | Numeric: median imputation + StandardScaler. Categorical: most-frequent imputation + one-hot (23 columns in total) |
| Models | Majority-class baseline, Logistic Regression (balanced), Random Forest, XGBoost (scale_pos_weight) |
| Tuning | GridSearchCV over C ∈ {0.001 … 100}, 5-fold stratified CV, ROC-AUC → C = 0.001 |
| Experiments | Class-weight ablation, feature selection, scaling ablation, bootstrap CIs |
| Explainability | shap.LinearExplainer on 500 test rows |
| Deployment | Exported joblib pipeline, loaded unchanged by this application |
"""
        )
        st.latex(r"\hat p(x)=\sigma\!\left(b+\textstyle\sum_{j=1}^{23} w_j\,\phi_j(x)\right),\qquad "
                 r"\hat y = \mathbb{1}[\hat p(x) > 0.5]")
        st.latex(r"\min_{w,b}\; \tfrac{1}{2}\lVert w\rVert_2^2 + C\sum_{i} \alpha_{y_i}\,"
                 r"\log\!\left(1+e^{-\tilde y_i (w^\top \phi(x_i)+b)}\right),\quad "
                 r"\alpha_y=\frac{n}{2\,n_y},\; C = 0.001")
        st.caption("φ = fitted preprocessing (imputation, standardisation, one-hot). α = 'balanced' class weights. "
                   "Inference cost is O(d) with d = 23, i.e. constant per request.")
    with tabs[2]:
        svg("architecture.svg")
        st.write("")
        svg("request_flow.svg")
        st.markdown(
            """
**Why this stack?** Python end to end reuses the exact scikit-learn pipeline the ML team exported, with no model
conversion. Streamlit gives an interactive UI in pure Python. FastAPI exposes the same code path over HTTP so it can
be stress-tested like a real service. There is no database: the app stores no personal data. Inputs exist only in
the user's session, and research results are versioned CSV files (see docs/DATA_SCHEMA.md).
"""
        )
    with tabs[3]:
        st.markdown(
            """
- **Predictive performance is modest.** Test ROC-AUC 0.583 (95% CI 0.568-0.600), precision 0.152 at recall 0.577.
- **Uncalibrated scores.** Balanced class weights move scores toward 0.5, so they are not probabilities of NRS.
- **Test-set reuse.** The test set was viewed during exploration, so test metrics may be slightly optimistic. Cross-validation results are reported alongside.
- **Population.** Japanese specified health check-up participants aged 41-74, 2014-2015. External validity is unknown.
- **Measurement.** NRS is self-reported. Units of numeric inputs are not stated in the codebook (shown units are inferred).
- **Association, not causation.** Explanations describe the model, not the biology.
- **Engineering scope.** Single-machine deployment. Load generator and server share the CPU.
- **Not a medical device.** No diagnosis, screening decision or treatment advice.
"""
        )
    with tabs[4]:
        c = st.columns(3)
        team = [("Zuhra Rahimova", "Machine Learning",
                 "Data preparation, model training and tuning, evaluation, SHAP, exported ML package."),
                ("Fotima Rahimova", "Research Paper & Presentation",
                 "IEEE paper (IMRaD), literature review, figures, presentation and narrative."),
                ("Aziza Hamidova", "Web Application, Integration, Testing & Engineering",
                 "Application architecture, model integration, validation, automated tests, benchmark and stress "
                 "harness, telemetry, documentation.")]
        for col, (name, role, body) in zip(c, team):
            with col:
                theme.card(f"{name}: {role}", body)
        st.write("")
        st.markdown(f"**Repository:** {config.GITHUB_URL}  \n**Course:** Scientific Research and Communication "
                    "(4-SRC-10-804), Central Asian University")
    with tabs[5]:
        for i, ref in enumerate(REFERENCES, 1):
            st.markdown(f"[{i}] {ref}")
