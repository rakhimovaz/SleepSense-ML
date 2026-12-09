"""Research Lab: every number is read from data/research/*.csv (see PROVENANCE.md)."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from sleepsense import research_data as rd
from ui import theme

METRICS = ["Precision", "Recall", "F1-score", "ROC-AUC", "Average Precision"]


def model_comparison_chart(source: str = "test") -> None:
    df = rd.load("model_comparison.csv" if source == "test" else "cross_validation.csv")
    fig = go.Figure()
    for _, row in df.iterrows():
        fig.add_bar(name=row["Model"], x=METRICS, y=[row[m] for m in METRICS],
                    marker_color=theme.MODEL_COLORS.get(row["Model"], theme.LAVENDER),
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
        colorscale=[[0, "#111735"], [1, theme.VIOLET]], showscale=False,
        hovertemplate="%{y}<br>%{x}<br>%{z:,} records<extra></extra>",
    ))
    fig.update_layout(title=model, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=40, b=10))
    theme.chart(fig, height=height)


def render() -> None:
    theme.page_header("Research Lab", "What the experiments show",
                      "Results exported from the team's ML notebook. Nothing on this page is re-computed or typed in "
                      "by hand except where a source file says so (see data/research/PROVENANCE.md).")
    try:
        _render()
    except rd.MissingResearchFile as exc:
        st.error(f"{exc}. The remaining pages still work.")


def _render() -> None:
    s = rd.dataset_summary()
    tabs = st.tabs(["Dataset", "Model comparison", "Confusion matrices", "Cross-validation",
                    "Experiments", "Uncertainty"])

    # ------------------------------------------------------------------ dataset
    with tabs[0]:
        c = st.columns(4)
        with c[0]:
            theme.kpi("Records", f"{int(s['Total records']):,}", f"{s['Columns in source file']} columns in source")
        with c[1]:
            theme.kpi("Age range", s["Age range (years)"], "years, in 2014")
        with c[2]:
            theme.kpi("Train / test", f"{int(s['Training samples']):,} / {int(s['Testing samples']):,}", s["Split"])
        with c[3]:
            theme.kpi("Target", "2015NRS", "code 2 = NRS present → class 1")
        left, right = st.columns(2)
        with left:
            fig = go.Figure(go.Pie(
                labels=["NRS absent (class 0)", "NRS present (class 1)"],
                values=[int(s["Class 0 (2015NRS code 1 - NRS absent)"]), int(s["Class 1 (2015NRS code 2 - NRS present)"])],
                hole=0.62, marker=dict(colors=[theme.CYAN, theme.PINK]), sort=False,
                hovertemplate="%{label}<br>%{value:,} records (%{percent})<extra></extra>"))
            fig.update_layout(title="Class distribution (all records)",
                              annotations=[dict(text=f"{float(s['Class 1 share (%)']):.1f}%<br>NRS", showarrow=False,
                                                font=dict(size=22, color="#fff"))])
            theme.chart(fig, height=360)
        with right:
            fig = go.Figure()
            for cls, color, label in [(0, theme.CYAN, "NRS absent"), (1, theme.PINK, "NRS present")]:
                fig.add_bar(name=label, x=["Training", "Testing"], marker_color=color,
                            y=[int(s[f"Training class {cls}"]), int(s[f"Testing class {cls}"])],
                            hovertemplate="%{x}: %{y:,}<extra>" + label + "</extra>")
            fig.update_layout(barmode="stack", title="Stratified 80/20 train-test split", yaxis_title="Records")
            theme.chart(fig, height=360)
        st.caption(f"Missing values after numeric conversion (training set): FPG {s['Missing FPG in training set after numeric coercion']}, "
                   f"HbA1c {s['Missing HbA1c in training set after numeric coercion']}; imputed with the training median "
                   "inside the pipeline. Source: Hidaka et al., Dryad (2020).")

    # ------------------------------------------------------------------ comparison
    with tabs[1]:
        model_comparison_chart("test")
        df = rd.load("model_comparison.csv")
        st.dataframe(df.style.format({c: "{:.4f}" for c in df.columns if c != "Model"})
                     .highlight_max(subset=["ROC-AUC", "Average Precision", "F1-score"], color="rgba(167,139,250,.35)"),
                     hide_index=True, use_container_width=True)
        st.markdown(
            "- The **majority-class baseline** has high accuracy (87.7%) only because 87.7% of people are class 0; "
            "it never detects NRS (recall 0). That is why accuracy is not the headline metric.\n"
            "- **Random Forest** almost never predicts NRS (recall 0.08%), despite similar accuracy.\n"
            "- **Logistic Regression** was selected: highest test ROC-AUC and F1, interpretable coefficients. "
            "XGBoost's Average Precision is marginally higher (0.1579 vs 0.1570).")

    # ------------------------------------------------------------------ confusion
    with tabs[2]:
        cols = st.columns(2)
        for i, m in enumerate(rd.MODEL_ORDER):
            with cols[i % 2]:
                confusion_heatmap(m)
        with st.expander("Provenance of each matrix"):
            st.dataframe(rd.load("confusion_matrices.csv")[["Model", "Source"]], hide_index=True, use_container_width=True)

    # ------------------------------------------------------------------ CV
    with tabs[3]:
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
        cv = rd.load("cross_validation.csv")
        st.dataframe(cv.style.format({c: "{:.4f}" for c in cv.columns if c != "Model"}), hide_index=True,
                     use_container_width=True)

    # ------------------------------------------------------------------ experiments
    with tabs[4]:
        st.markdown("##### Diagnostic experiment: class weighting (5-fold CV, best LR)")
        diag = rd.load("diagnostic_experiment.csv")
        fig = go.Figure()
        for _, row in diag.iterrows():
            fig.add_bar(name=f"class_weight = {row['Class Weight']}", x=METRICS, y=[row[m] for m in METRICS])
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 1]))
        theme.chart(fig, height=340)
        st.caption("Without class weighting the model predicts only class 0 (recall 0) while ROC-AUC is almost "
                   "unchanged: ranking ability is the same, the decision threshold is what moves.")
        a, b = st.columns(2)
        for col, name, title in [(a, "feature_selection.csv", "Feature selection (SelectPercentile, top 50%)"),
                                 (b, "preprocessing_comparison.csv", "Preprocessing: with vs without StandardScaler")]:
            with col:
                st.markdown(f"##### {title}")
                df = rd.load(name)
                fig = go.Figure()
                for _, row in df.iterrows():
                    fig.add_bar(name=row["Variant"], x=["ROC-AUC", "AP", "F1", "Recall"],
                                y=[row["ROC-AUC"], row["AP"], row["F1"], row["Recall"]])
                fig.update_layout(barmode="group", yaxis=dict(range=[0, 0.7]))
                theme.chart(fig, height=300)
                st.dataframe(df, hide_index=True, use_container_width=True)
        st.caption("Values in these two tables were transcribed from notebook output, rounded to 4 decimals.")

    # ------------------------------------------------------------------ uncertainty
    with tabs[5]:
        ci = rd.load("bootstrap_ci.csv")
        fig = go.Figure(go.Scatter(
            x=ci["Bootstrap Mean"], y=ci["Metric"], mode="markers",
            marker=dict(size=14, color=theme.VIOLET),
            error_x=dict(type="data", symmetric=False, array=ci["95% CI Upper"] - ci["Bootstrap Mean"],
                         arrayminus=ci["Bootstrap Mean"] - ci["95% CI Lower"], color=theme.LAVENDER, thickness=2),
            hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig.update_layout(title="Logistic Regression on the test set: 95% bootstrap confidence intervals (1,000 resamples)",
                          xaxis=dict(range=[0, 1], title="Score"))
        theme.chart(fig, height=380)
        st.dataframe(ci, hide_index=True, use_container_width=True)
        st.caption("The ROC-AUC interval (0.568-0.600) excludes 0.5, so the model ranks better than chance, "
                   "but the effect is small.")
