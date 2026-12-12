"""Research: study design, data, models, evaluation, SHAP, limitations, references.

Every number is read from data/research/*.csv (see PROVENANCE.md).
"""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from sleepsense import research_data as rd
from sleepsense.schema import ARTICLE_DOI_URL, DATA_SOURCE_URL, FEATURE_BY_NAME
from ui import nav, theme, visuals

METRICS = ["Precision", "Recall", "F1-score", "ROC-AUC", "Average Precision"]
GENDER = {1: "Male (code 1)", 2: "Female (code 2)"}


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


def model_comparison_chart(source: str = "test") -> None:
    df = rd.load("model_comparison.csv" if source == "test" else "cross_validation.csv")
    fig = go.Figure()
    for _, row in df.iterrows():
        fig.add_bar(name=row["Model"], x=METRICS, y=[row[m] for m in METRICS],
                    marker=dict(color=theme.MODEL_COLORS.get(row["Model"], theme.LAVENDER), cornerradius=6),
                    hovertemplate=f"<b>{row['Model']}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>")
    title = ("Held-out test set (n = 9,897)" if source == "test"
             else "5-fold stratified cross-validation (training set, mean of 5 folds)")
    fig.update_layout(barmode="group", title=title, yaxis=dict(range=[0, 1], title="Score"))
    theme.chart(fig, height=420)


def confusion_heatmap(model: str, height: int = 300) -> None:
    cm = rd.confusion(model)
    total = cm.to_numpy().sum()
    text = [[f"{v:,}<br>({v / total:.1%})" for v in row] for row in cm.to_numpy()]
    fig = go.Figure(go.Heatmap(
        z=cm.to_numpy(), x=list(cm.columns), y=list(cm.index), text=text, texttemplate="%{text}",
        colorscale=[[0, "#121842"], [1, theme.DEEP_VIOLET]], showscale=False,
        hovertemplate="%{y}<br>%{x}<br>%{z:,} records<extra></extra>",
    ))
    fig.update_layout(title=model, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=44, b=10))
    theme.chart(fig, height=height)


def _fmt(df, skip=("Model", "Variant", "Metric", "Class Weight")):
    return df.style.format({c: "{:.4f}" for c in df.columns if c not in skip and df[c].dtype.kind == "f"})


def _stats() -> str:
    """Four headline numbers, each read from the exported research files."""
    s = rd.dataset_summary()
    fm = rd.load("final_model_metrics.csv").set_index("Model")
    ci = rd.load("bootstrap_confidence_intervals.csv").set_index("Metric")
    lr = fm.loc["Logistic Regression"]
    cards = [
        (f"{int(s['Total records']):,}", "health check-up records",
         f"adults aged {s['Age range (years)']} · Dryad, Hidaka et al. 2020"),
        (s["Model features"], "routine 2014 variables", "6 measurements · 7 lifestyle habits"),
        (f"{lr['ROC-AUC']:.3f}", "test ROC-AUC",
         f"95% CI {ci.loc['ROC-AUC', '95% CI Lower']:.3f}–{ci.loc['ROC-AUC', '95% CI Upper']:.3f} · chance = 0.500"),
        (f"{lr['Recall']:.1%}", "of NRS cases detected",
         f"precision {lr['Precision']:.1%} · n = {int(s['Testing samples']):,} test records"),
    ]
    return "".join(f'<div class="ss-stat"><div class="v">{theme.esc(v)}</div><div class="l">{theme.esc(label)}</div>'
                   f'<div class="s">{theme.esc(sub)}</div></div>' for v, label, sub in cards)


def _findings() -> None:
    try:
        g = rd.shap_grouped()
        ranks, runs = rd.shap_stability()
        fm = rd.load("final_model_metrics.csv").set_index("Model")
        smote = rd.load("smote_comparison.csv").set_index("Model")
        meta = rd.model_metadata()
    except rd.MissingResearchFile as exc:
        st.warning(str(exc))
        return
    top4 = ", ".join(FEATURE_BY_NAME[n].label.lower() for n in g["original"].head(4))
    lr, base = fm.loc["Logistic Regression"], fm.loc["Baseline"]
    items = [
        ("Modest but real signal",
         f"Test ROC-AUC {lr['ROC-AUC']:.3f} against {base['ROC-AUC']:.3f} for the majority baseline, "
         f"which is {base['Accuracy']:.1%} accurate yet detects no NRS cases."),
        ("What the model relies on", f"Largest grouped SHAP importance: {top4}."),
        ("Stable explanations",
         f"Feature ranking across {len(runs)} bootstrap resamples: mean Spearman ρ "
         f"{runs['Spearman Correlation'].mean():.4f} (minimum {runs['Spearman Correlation'].min():.4f})."),
        ("Imbalance handled simply",
         f"Class weighting (CV ROC-AUC {smote.loc['LR with class weighting', 'ROC-AUC']:.3f}) matched or beat "
         f"SMOTENC ({smote.loc['LR with SMOTENC', 'ROC-AUC']:.3f}). Decision threshold fixed at "
         f"{meta['default_threshold']:.2f}."),
    ]
    cards = "".join(f'<div class="ss-card compact"><h4>{theme.esc(title)}</h4><p>{theme.esc(body)}</p></div>'
                    for title, body in items)
    theme.html('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:1rem">'
               f'{cards}</div>')


def _overview() -> None:
    try:
        theme.html(f'<div class="ss-stats">{_stats()}</div>')
    except (rd.MissingResearchFile, KeyError) as exc:
        st.warning(f"Research statistics unavailable: {exc}")
    theme.section("Main findings")
    _findings()
    st.markdown(
        """
### Research problem
Non-restorative sleep (NRS) is waking up feeling unrefreshed. It is common in middle-aged and older adults and is
linked to poorer health. Routine annual health check-ups already collect body measurements, blood tests and lifestyle
answers. We ask whether these data can flag who is likely to report NRS **one year later**, and how such a model can be
deployed transparently and reliably.

### Research questions
- **RQ1 (prediction):** Using 13 health and lifestyle variables from 2014, how well can machine-learning models predict
  2015 NRS compared with a majority-class baseline? *Metrics: ROC-AUC, Average Precision, recall, precision, F1.*
- **RQ2 (explanation):** Which variables does the selected model rely on most? *Metric: mean |SHAP|, coefficients.*
- **RQ3 (engineering):** Can the model be served as an interactive web application with low latency, and where is its
  breaking point under load? *Metrics: mean and P95 latency, throughput, memory, error rate.*

### Objectives
1. Compare Logistic Regression, Random Forest and XGBoost against a majority-class baseline on imbalanced data.
2. Explain the selected model globally (SHAP) and per prediction.
3. Deliver a reproducible, tested web application with automated benchmarking and stress testing.
"""
    )


def _dataset() -> None:
    s = rd.dataset_summary()
    c = st.columns(4)
    with c[0]:
        theme.kpi("Records", f"{int(s['Total records']):,}", f"{s['Columns in source file']} columns in source")
    with c[1]:
        theme.kpi("Age range", s["Age range (years)"], "years, in 2014")
    with c[2]:
        theme.kpi("Train / test", f"{int(s['Training samples']):,} / {int(s['Testing samples']):,}", s["Split"])
    with c[3]:
        theme.kpi("Target", "2015NRS", "code 2 = NRS present → class 1")
    st.write("")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Pie(
            labels=["NRS absent (class 0)", "NRS present (class 1)"],
            values=[int(s["Class 0 (2015NRS code 1 - NRS absent)"]), int(s["Class 1 (2015NRS code 2 - NRS present)"])],
            hole=0.66, marker=dict(colors=[theme.DEEP_CYAN, theme.VIOLET], line=dict(color="#0a0f2e", width=3)),
            sort=False, hovertemplate="%{label}<br>%{value:,} records (%{percent})<extra></extra>"))
        fig.update_layout(title="Class distribution (all records)",
                          annotations=[dict(text=f"{float(s['Class 1 share (%)']):.1f}%<br>NRS", showarrow=False,
                                            font=dict(size=22, color="#fff"))])
        theme.chart(fig, height=360)
    with right:
        fig = go.Figure()
        for cls, color, label in [(0, theme.DEEP_CYAN, "NRS absent"), (1, theme.VIOLET, "NRS present")]:
            fig.add_bar(name=label, x=["Training", "Testing"], marker=dict(color=color, cornerradius=6),
                        y=[int(s[f"Training class {cls}"]), int(s[f"Testing class {cls}"])],
                        hovertemplate="%{x}: %{y:,}<extra>" + label + "</extra>")
        fig.update_layout(barmode="stack", title="Stratified 80/20 train-test split", yaxis_title="Records")
        theme.chart(fig, height=360)
    meta = rd.model_metadata()
    st.caption(f"Missing values after numeric conversion (training set): FPG {s['Missing FPG in training set after numeric coercion']}, "
               f"HbA1c {s['Missing HbA1c in training set after numeric coercion']}; imputed with the training median "
               "inside the pipeline. Source: Hidaka et al., Dryad (2020).")
    theme.note(f"<b>Label mapping.</b> 2015NRS code 1 → class 0 (NRS absent), code 2 → class 1 (NRS present). "
               f"Notebook step 31 reports this as consistent with the Dryad usage notes; the exported "
               f"model_metadata.json still records <code>target_mapping_verified = "
               f"{str(meta.get('target_mapping_verified')).lower()}</code>, so the app treats the clinical meaning of "
               f"the labels as requiring source verification.")


def _test_comparison() -> None:
    model_comparison_chart("test")
    df = rd.load("model_comparison.csv")
    st.dataframe(_fmt(df).highlight_max(subset=["ROC-AUC", "Average Precision", "F1-score"],
                                        color="rgba(167,139,250,.35)"),
                 hide_index=True, use_container_width=True)
    st.markdown(
        "- The **majority-class baseline** has high accuracy (87.7%) only because 87.7% of people are class 0; "
        "it never detects NRS (recall 0). That is why accuracy is not the headline metric.\n"
        "- **Random Forest** almost never predicts NRS (recall 0.08%), despite similar accuracy.\n"
        "- **Logistic Regression** was selected: highest test ROC-AUC and F1, interpretable coefficients. "
        "XGBoost's Average Precision is marginally higher (0.1579 vs 0.1570).")


def _final_evaluation() -> None:
    fm = rd.load("final_model_metrics.csv")
    lr = fm.set_index("Model").loc["Logistic Regression"]
    k = st.columns(4)
    for col, (label, key, sub) in zip(k, [("Balanced accuracy", "Balanced Accuracy", "mean of recall and specificity"),
                                          ("Recall", "Recall", "NRS cases detected"),
                                          ("Specificity", "Specificity", "non-NRS correctly cleared"),
                                          ("Precision", "Precision", "positive predictions correct")]):
        with col:
            theme.kpi(label, f"{lr[key]:.3f}", sub)
    st.write("")
    st.dataframe(_fmt(fm), hide_index=True, use_container_width=True)
    a, b = st.columns([1, 1.15])
    with a:
        confusion_heatmap("Logistic Regression", height=330)
    with b:
        ci = rd.load("bootstrap_confidence_intervals.csv")
        fig = go.Figure(go.Scatter(
            x=ci["Bootstrap Mean"], y=ci["Metric"], mode="markers",
            marker=dict(size=13, color=theme.VIOLET, line=dict(color="#fff", width=1)),
            error_x=dict(type="data", symmetric=False, array=ci["95% CI Upper"] - ci["Bootstrap Mean"],
                         arrayminus=ci["Bootstrap Mean"] - ci["95% CI Lower"], color=theme.CYAN, thickness=2),
            hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig.update_layout(title="95% bootstrap CIs, Logistic Regression (1,000 resamples)",
                          xaxis=dict(range=[0, 1], title="Score"))
        theme.chart(fig, height=330)
    st.dataframe(_fmt(ci), hide_index=True, use_container_width=True)
    st.caption("Test set, n = 9,897, decision threshold 0.50. The ROC-AUC interval excludes 0.5, so the model "
               "ranks better than chance, but the effect is small. The bootstrap resamples test rows with a fixed "
               "model (notebook step 34.2).")


def _cross_validation() -> None:
    model_comparison_chart("cv")
    folds = rd.load("cross_validation_folds.csv")
    metric = st.segmented_control("Fold metric", ["roc_auc", "average_precision", "recall", "f1", "precision"],
                                  default="roc_auc", key="cv_metric") or "roc_auc"
    fig = go.Figure()
    for m in rd.MODEL_ORDER:
        sub = folds[folds["Model"] == m]
        fig.add_trace(go.Box(y=sub[metric], name=m, boxpoints="all", jitter=0.3, pointpos=0,
                             marker=dict(color=theme.MODEL_COLORS[m], size=9), line=dict(color=theme.MODEL_COLORS[m]),
                             customdata=sub["Fold"], hovertemplate="Fold %{customdata}: %{y:.4f}<extra>" + m + "</extra>"))
    fig.update_layout(title=f"Per-fold {metric} (5 folds)", showlegend=False)
    theme.chart(fig, height=380)
    st.dataframe(_fmt(rd.load("cross_validation.csv")), hide_index=True, use_container_width=True)


def _imbalance() -> None:
    sm = rd.load("smote_comparison.csv")
    fig = go.Figure()
    colors = ["#6b7280", theme.VIOLET, theme.CYAN]
    for color, (_, row) in zip(colors, sm.iterrows()):
        fig.add_bar(name=row["Model"], x=METRICS, y=[row[m] for m in METRICS],
                    error_y=dict(type="data", array=[row[f"{m} Std"] for m in METRICS], color="rgba(255,255,255,.55)"),
                    marker=dict(color=color, cornerradius=6),
                    hovertemplate=f"<b>{row['Model']}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>")
    fig.update_layout(barmode="group", title="Handling class imbalance: 5-fold CV mean ± SD (training set)",
                      yaxis=dict(range=[0, 0.75], title="Score"))
    theme.chart(fig, height=400)
    st.dataframe(_fmt(sm), hide_index=True, use_container_width=True)
    st.markdown(
        "- **Without balancing** the model predicts only class 0 (recall 0) although ROC-AUC barely changes: "
        "ranking ability is the same, only the decision boundary moves.\n"
        "- **SMOTENC** (synthetic oversampling for mixed numeric and categorical data, applied inside each "
        "training fold) gave lower ROC-AUC, Average Precision and recall than simple **class weighting**.\n"
        "- The deployed model therefore uses `class_weight='balanced'`, no resampling.")


def _threshold() -> None:
    th = rd.load("threshold_optimization.csv")
    meta = rd.model_metadata()
    exp_t, def_t = meta["experimental_optimized_threshold"], meta["default_threshold"]
    fig = go.Figure()
    for m, color in [("Precision", theme.PINK), ("Recall", theme.CYAN), ("Specificity", theme.AMBER),
                     ("F1-score", theme.VIOLET)]:
        fig.add_scatter(x=th["Threshold"], y=th[m], name=m, mode="lines", line=dict(color=color, width=2.6),
                        hovertemplate=f"threshold %{{x:.2f}}<br>{m}: %{{y:.4f}}<extra></extra>")
    fig.add_vline(x=def_t, line=dict(color="#ffffff", width=2), annotation_text=f"deployed {def_t:.2f}",
                  annotation_position="top right")
    fig.add_vline(x=exp_t, line=dict(color=theme.LAVENDER, width=1.5, dash="dot"),
                  annotation_text=f"max F1 {exp_t:.2f}", annotation_position="top left")
    fig.update_layout(title="Threshold analysis on out-of-fold training predictions (5-fold CV)",
                      xaxis_title="Decision threshold", yaxis=dict(range=[0, 1.02], title="Score"))
    theme.chart(fig, height=420)
    row = lambda t: th.loc[(th["Threshold"] - t).abs().idxmin()]  # noqa: E731
    r50, r49 = row(def_t), row(exp_t)
    c1, c2 = st.columns(2)
    with c1:
        theme.kpi(f"Deployed threshold {def_t:.2f}", f"F1 {r50['F1-score']:.4f}",
                  f"recall {r50['Recall']:.3f} · precision {r50['Precision']:.3f} · specificity {r50['Specificity']:.3f}")
    with c2:
        theme.kpi(f"Experimental threshold {exp_t:.2f}", f"F1 {r49['F1-score']:.4f}",
                  f"recall {r49['Recall']:.3f} · precision {r49['Precision']:.3f} · specificity {r49['Specificity']:.3f}")
    st.write("")
    theme.note(f"The F1-optimal threshold ({exp_t:.2f}) was found on training-set cross-validation only, never on the "
               f"test set. It improves F1 by {r49['F1-score'] - r50['F1-score']:.4f}, trading specificity for recall. "
               f"Because the gain is negligible and scores are uncalibrated, <b>the website keeps the default "
               f"threshold of {def_t:.2f}</b> for every prediction. The experimental value is reported, not used.")


def _subgroups() -> None:
    g = rd.load("gender_subgroup_analysis.csv").copy()
    g["Group"] = g["Gender Code"].map(GENDER)
    c = st.columns(2)
    for col, (_, r) in zip(c, g.iterrows()):
        with col:
            theme.kpi(r["Group"], f"{int(r['Samples']):,} test records",
                      f"{int(r['Positive Cases'])} NRS cases · prevalence {r['Prevalence']:.1%}")
    st.write("")
    sub_metrics = ["Recall", "Specificity", "Precision", "F1-score", "ROC-AUC", "Average Precision"]
    fig = go.Figure()
    for color, (_, r) in zip([theme.CYAN, theme.PINK], g.iterrows()):
        fig.add_bar(name=r["Group"], x=sub_metrics, y=[r[m] for m in sub_metrics],
                    marker=dict(color=color, cornerradius=6),
                    hovertemplate=f"<b>{r['Group']}</b><br>%{{x}}: %{{y:.4f}}<extra></extra>")
    fig.update_layout(barmode="group", title="Logistic Regression by gender (test set, threshold 0.50)",
                      yaxis=dict(range=[0, 1], title="Score"))
    theme.chart(fig, height=400)
    st.dataframe(_fmt(g.drop(columns=["Group"])), hide_index=True, use_container_width=True)
    st.markdown(
        "- Ranking ability is similar for both groups (ROC-AUC 0.577 vs 0.571).\n"
        "- At the shared 0.50 threshold the model flags women more often: higher recall (0.659 vs 0.478) "
        "but lower specificity (0.446 vs 0.638). NRS prevalence is also higher among women (14.1% vs 10.6%).\n"
        "- Gender codes follow the dataset codebook. This is a descriptive check, not a fairness certification.")


def _ablations() -> None:
    a, b = st.columns(2)
    for col, name, title in [(a, "feature_selection_comparison.csv", "Feature selection (SelectPercentile, top 50%)"),
                             (b, "preprocessing_comparison.csv", "Preprocessing: with vs without StandardScaler")]:
        with col:
            theme.section(title)
            df = rd.load(name)
            fig = go.Figure()
            for color, (_, row) in zip([theme.VIOLET, theme.CYAN], df.iterrows()):
                fig.add_bar(name=row["Variant"], x=["ROC-AUC", "AP", "F1", "Recall"],
                            y=[row["ROC-AUC"], row["AP"], row["F1"], row["Recall"]],
                            marker=dict(color=color, cornerradius=6))
            fig.update_layout(barmode="group", yaxis=dict(range=[0, 0.7]))
            theme.chart(fig, height=300)
            st.dataframe(_fmt(df), hide_index=True, use_container_width=True)
    st.caption("5-fold stratified CV on the training set. Neither change improved ROC-AUC or Average Precision, "
               "so all 13 features and the StandardScaler were kept.")


def _figures() -> None:
    st.caption("Original figures exported by the ML notebook, shown unchanged. Download the vector PDF for the paper.")
    a, b = st.columns(2)
    with a:
        visuals.research_figure("roc_curves")
    with b:
        visuals.research_figure("pr_curves")
    a, b = st.columns(2)
    with a:
        visuals.research_figure("final_confusion_matrix")
    with b:
        visuals.research_figure("threshold_optimization")


def _methodology() -> None:
    st.markdown(
        """
| Step | What was done (notebook) |
|---|---|
| Data | Dryad health check-up dataset, 49,483 adults aged 41-74, no duplicates |
| Target | 2015NRS: code 1 → class 0 (absent), code 2 → class 1 (present); 12.26% positive. Mapping documented in notebook step 31; metadata flag `target_mapping_verified` is still `false` |
| Features | 13 variables from 2014: 6 numeric, 7 categorical |
| Split | Stratified 80/20, random_state = 42 (39,586 / 9,897) |
| Preprocessing | Numeric: median imputation + StandardScaler. Categorical: most-frequent imputation + one-hot (23 columns in total) |
| Models | Majority-class baseline, Logistic Regression (balanced), Random Forest, XGBoost (scale_pos_weight) |
| Tuning | GridSearchCV over C ∈ {0.001 … 100}, 5-fold stratified CV, ROC-AUC → C = 0.001 |
| Imbalance | Class-weight ablation; SMOTENC oversampling inside CV folds compared with `class_weight='balanced'` (kept) |
| Threshold | F1 sweep 0.10-0.90 on out-of-fold training predictions → 0.49 (experimental, not deployed); deployed threshold 0.50 |
| Experiments | Feature selection, scaling ablation, bootstrap CIs (1,000 resamples), gender subgroup analysis |
| Explainability | shap.LinearExplainer on 500 test rows; exact grouped SHAP per original variable; ranking stability over 100 bootstrap resamples |
| Deployment | Final exported joblib pipeline + metadata + input schema, loaded unchanged by this application (SHA-256 pinned by tests) |
"""
    )
    st.latex(r"\hat p(x)=\sigma\!\left(b+\textstyle\sum_{j=1}^{23} w_j\,\phi_j(x)\right),\qquad "
             r"\hat y = \mathbb{1}[\hat p(x) > 0.5]")
    st.latex(r"\min_{w,b}\; \tfrac{1}{2}\lVert w\rVert_2^2 + C\sum_{i} \alpha_{y_i}\,"
             r"\log\!\left(1+e^{-\tilde y_i (w^\top \phi(x_i)+b)}\right),\quad "
             r"\alpha_y=\frac{n}{2\,n_y},\; C = 0.001")
    st.caption("φ = fitted preprocessing (imputation, standardisation, one-hot). α = 'balanced' class weights. "
               "Inference cost is O(d) with d = 23, i.e. constant per request.")


def _limitations() -> None:
    st.markdown(
        """
- **Predictive performance is modest.** Test ROC-AUC 0.583 (95% CI 0.568-0.600), precision 0.152 at recall 0.577.
- **Uncalibrated scores.** Balanced class weights move scores toward 0.5, so they are not probabilities of NRS.
- **Test-set reuse.** The test set was viewed during exploration, so test metrics may be slightly optimistic. Cross-validation results are reported alongside.
- **Population.** Japanese specified health check-up participants aged 41-74, 2014-2015, one dataset, no external validation.
- **Measurement.** NRS is self-reported. Units of numeric inputs are not stated in the codebook (shown units are inferred).
- **Labels.** The exported metadata marks the clinical meaning of the target labels as still requiring source verification.
- **Subgroups.** At the shared 0.50 threshold, recall and specificity differ between men and women (Model evaluation → Subgroups).
- **Association, not causation.** Explanations describe the model, not the biology.
- **Engineering scope.** Reported performance numbers come from one local machine; the public website runs on shared cloud hardware.
- **Not a medical device.** No diagnosis, screening decision or treatment advice.
"""
    )
    st.caption("Limitations recorded in models/model_metadata.json: "
               + "; ".join(rd.model_metadata().get("limitations", [])) + ".")


def _references() -> None:
    for i, ref in enumerate(REFERENCES, 1):
        st.markdown(f"[{i}] {ref}")


def _models() -> None:
    tabs = st.tabs(["Test set", "Cross-validation"])
    with tabs[0]:
        _test_comparison()
    with tabs[1]:
        _cross_validation()


def _evaluation() -> None:
    parts = [("Final model", _final_evaluation), ("Class imbalance", _imbalance), ("Threshold", _threshold),
             ("Subgroups", _subgroups), ("Ablations", _ablations), ("Notebook figures", _figures)]
    for tab, (_, draw) in zip(st.tabs([name for name, _ in parts]), parts):
        with tab:
            draw()


def _explainability() -> None:
    from views import xai  # imported here: xai uses the assessment view, which is not needed for the other sections
    xai.render_section()


SECTIONS = {
    "Overview": _overview, "Dataset": _dataset, "Methodology": _methodology, "Model comparison": _models,
    "Model evaluation": _evaluation, "Explainability (SHAP)": _explainability, "Limitations": _limitations,
    "References": _references,
}


def render() -> None:
    theme.page_header("Research", "What we studied and what we found",
                      "Can a routine health check-up help predict who will report waking up unrefreshed one year later? "
                      "All results here come from the files exported by the team's final machine-learning notebook.")
    section = nav.sections("research_section", list(SECTIONS))
    try:
        SECTIONS[section]()
    except rd.MissingResearchFile as exc:
        st.error(f"{exc}. The remaining sections still work.")
