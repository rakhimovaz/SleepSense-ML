"""Explainable AI: global SHAP (exported), grouping, model coefficients, individual explanation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sleepsense import research_data as rd
from sleepsense.inference import ModelLoadError, get_service
from sleepsense.schema import DEMO_PROFILE, FEATURE_BY_NAME, pretty_feature
from ui import theme
from views.assessment import contribution_chart, run_prediction


def global_shap_chart(top: int = 23, height: int = 620) -> None:
    df = rd.shap_importance().head(top).iloc[::-1]
    colors = [theme.CYAN if f.startswith("num__") else theme.VIOLET for f in df["Feature"]]
    fig = go.Figure(go.Bar(x=df["Importance"], y=df["label"], orientation="h", marker_color=colors,
                           customdata=df["Feature"],
                           hovertemplate="<b>%{y}</b><br>%{customdata}<br>mean |SHAP| = %{x:.4f}<extra></extra>"))
    fig.update_layout(title="Global importance: mean |SHAP value| (cyan = measurement, violet = habit category)",
                      xaxis_title="mean |SHAP| (log-odds units)")
    theme.chart(fig, height=height)


def grouped_shap_chart(height: int = 420) -> None:
    g = rd.shap_grouped()
    g["label"] = g["original"].map(lambda n: FEATURE_BY_NAME[n].label)
    g = g.iloc[::-1]
    fig = go.Figure(go.Bar(x=g["Importance"], y=g["label"], orientation="h", marker_color=theme.LAVENDER,
                           hovertemplate="<b>%{y}</b><br>Σ mean |SHAP| = %{x:.4f}<extra></extra>"))
    fig.update_layout(title="Grouped by original feature (sum over one-hot columns)", xaxis_title="Σ mean |SHAP|")
    theme.chart(fig, height=height)


def render() -> None:
    theme.page_header("Explainable AI", "How the model makes its decisions",
                      "SHAP values were computed by the ML team with shap.LinearExplainer and exported as mean absolute "
                      "values. Individual explanations below are computed live from the deployed model.")
    theme.html("""<div class="ss-card"><h4>What is SHAP, in plain words?</h4><p>
        SHAP splits a model's output into one contribution per input, like splitting a restaurant bill fairly among
        friends. Large absolute values mean that input moves the model's score a lot. The direction and size describe
        <b>how this model reacts to the data</b>. They do <b>not</b> show that changing a habit would change someone's sleep:
        these are associations in observational data, not causes.</p></div>""")
    st.write("")
    tabs = st.tabs(["Global importance", "Grouped features", "Model direction", "Individual explanation"])
    try:
        with tabs[0]:
            global_shap_chart()
            st.info("A SHAP beeswarm (summary) plot needs per-sample SHAP values. Only the mean |SHAP| per feature was "
                    "exported (data/research/shap_importance.csv), so the beeswarm is shown in the notebook "
                    "(step 28.2) and not re-drawn here.")
        with tabs[1]:
            grouped_shap_chart()
            st.caption("Summing mean |SHAP| over the one-hot columns of a variable gives an upper bound of that "
                       "variable's true grouped importance. Per-sample values would be needed for the exact figure. "
                       "By this measure the top four are Exercise, Physical activity, Age and Meals near bedtime.")
    except rd.MissingResearchFile as exc:
        st.error(str(exc))

    with tabs[2]:
        _coefficients()

    with tabs[3]:
        result = st.session_state.get("assessment_result")
        if not result or "prediction" not in result:
            st.caption("No assessment yet. Showing the synthetic demo profile.")
            result = run_prediction(dict(DEMO_PROFILE))
        if "prediction" in result:
            p = result["prediction"]
            st.markdown(f'<span class="ss-pill">{theme.esc(p.class_short)}</span>'
                        f'<span class="ss-pill">score {p.probability:.3f}</span>', unsafe_allow_html=True)
            contribution_chart(result["explanation"])
            _waterfall(result["explanation"])
            st.caption("Exact decomposition of this model's log-odds: reference + Σ contributions = output. "
                       "Linear SHAP uses the background mean for every column. Here habits use the most common "
                       "answer, so the values are close to SHAP but not identical.")
        else:
            st.error("Could not compute an explanation.")


def _waterfall(expl) -> None:
    t = expl.table
    fig = go.Figure(go.Waterfall(
        orientation="v", measure=["absolute"] + ["relative"] * len(t) + ["total"],
        x=["Reference"] + list(t["label"]) + ["This profile"],
        y=[expl.reference_logit] + list(t["contribution"]) + [0],
        increasing=dict(marker=dict(color=theme.PINK)), decreasing=dict(marker=dict(color=theme.CYAN)),
        totals=dict(marker=dict(color=theme.VIOLET)), connector=dict(line=dict(color="rgba(196,181,253,.3)")),
        hovertemplate="%{x}: %{y:+.4f}<extra></extra>"))
    fig.update_layout(title="Log-odds waterfall", yaxis_title="log-odds", xaxis_tickangle=-35)
    theme.chart(fig, height=420)


def _coefficients() -> None:
    try:
        service = get_service()
    except ModelLoadError as exc:
        st.error(str(exc))
        return
    pre = service.pipeline.named_steps["preprocessing"]
    coef = service.pipeline.named_steps["classifier"].coef_[0]
    df = pd.DataFrame({"name": pre.get_feature_names_out(), "coef": coef})
    df["label"] = df["name"].map(pretty_feature)
    df = df.reindex(df["coef"].abs().sort_values().index)
    fig = go.Figure(go.Bar(x=df["coef"], y=df["label"], orientation="h",
                           marker_color=np.where(df["coef"] > 0, theme.PINK, theme.CYAN),
                           hovertemplate="<b>%{y}</b><br>coefficient %{x:+.4f}<extra></extra>"))
    fig.update_layout(title="Logistic-regression coefficients of the deployed model (read from the .joblib file)",
                      xaxis_title="log-odds per 1 SD (measurements) or for the category (habits)")
    theme.chart(fig, height=620)
    st.caption("Pink pushes toward 'NRS predicted', cyan away from it. Strong regularisation (C = 0.001) keeps all "
               "coefficients small. For a habit, compare its categories with each other, e.g. Exercise = Present vs Absent; "
               "an isolated value has no meaning on its own.")
