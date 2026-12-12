"""Explainability section of the Research page: global and grouped SHAP (exported), stability, coefficients, individual explanation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sleepsense import research_data as rd
from sleepsense.inference import ModelLoadError, get_service
from sleepsense.schema import DEMO_PROFILE, FEATURE_BY_NAME, pretty_feature
from ui import theme, visuals
from views.assessment import contribution_chart, run_prediction


def global_shap_chart(top: int = 23, height: int = 620) -> None:
    df = rd.shap_importance().head(top).iloc[::-1]
    colors = [theme.CYAN if f.startswith("num__") else theme.VIOLET for f in df["Feature"]]
    fig = go.Figure(go.Bar(x=df["Importance"], y=df["label"], orientation="h", marker=dict(color=colors, cornerradius=5),
                           customdata=df["Feature"],
                           hovertemplate="<b>%{y}</b><br>%{customdata}<br>mean |SHAP| = %{x:.4f}<extra></extra>"))
    fig.update_layout(title="Global importance: mean |SHAP value| (cyan = measurement, violet = habit category)",
                      xaxis_title="mean |SHAP| (log-odds units)")
    theme.chart(fig, height=height)


def grouped_shap_chart(height: int = 420) -> None:
    g = rd.shap_grouped()
    g["label"] = g["original"].map(lambda n: FEATURE_BY_NAME[n].label)
    g = g.iloc[::-1]
    fig = go.Figure(go.Bar(x=g["Importance"], y=g["label"], orientation="h",
                           marker=dict(color=g["Importance"], colorscale=[[0, theme.DEEP_VIOLET], [1, theme.CYAN]],
                                       cornerradius=5),
                           hovertemplate="<b>%{y}</b><br>mean |Σ SHAP| = %{x:.4f}<extra></extra>"))
    fig.update_layout(title="Grouped SHAP importance by original variable", xaxis_title="mean |Σ SHAP| (log-odds units)")
    theme.chart(fig, height=height)


def render_section() -> None:
    theme.html("""<div class="ss-card compact"><h4>What is SHAP, in plain words?</h4><p>
        SHAP splits a model's output into one contribution per input, like splitting a restaurant bill fairly among
        friends. Large absolute values mean that input moves the model's score a lot. The direction and size describe
        <b>how this model reacts to the data</b>. They do <b>not</b> show that changing a habit would change someone's sleep:
        these are associations in observational data, not causes.</p></div>""")
    st.caption("SHAP values were computed by the ML team with shap.LinearExplainer and exported as mean absolute values. "
               "Individual explanations are computed live from the deployed model.")
    tabs = st.tabs(["Grouped importance", "Stability", "Encoded columns", "Model direction", "Individual explanation",
                    "Notebook figures"])
    try:
        with tabs[0]:
            grouped_shap_chart()
            with st.expander("See the same importance as a picture of the model"):
                theme.html(f'<div class="ss-viz">{visuals.constellation_svg()}</div>')
                st.caption("The 13 inputs feed one logistic-regression output. Line width is each input's grouped SHAP "
                           "importance.")
            st.caption("Exact grouped importance exported by the notebook (step 37): for each of 500 test rows the SHAP "
                       "values of a variable's one-hot columns are summed, then the mean absolute value is taken. "
                       "The top four are Exercise habit, Physical-activity habit, Age and Meals close to bedtime.")
        with tabs[1]:
            _stability()
        with tabs[2]:
            global_shap_chart()
            st.caption("Mean |SHAP| of each transformed column (23 columns after one-hot encoding). For a habit, both of "
                       "its categories appear; read them together, or use the grouped view.")
    except rd.MissingResearchFile as exc:
        st.error(str(exc))

    with tabs[3]:
        _coefficients()

    with tabs[5]:
        a, b = st.columns(2)
        with a:
            visuals.research_figure("shap_beeswarm")
        with b:
            visuals.research_figure("shap_waterfall")
        st.caption("Beeswarm: every dot is one of 500 test rows; colour is the transformed feature value. Waterfall: "
                   "SHAP explanation of the first sampled test row, from the notebook. Both use shap.LinearExplainer "
                   "with a background of 500 training rows; the beeswarm shows the top 15 of 23 encoded columns.")

    with tabs[4]:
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


def _stability() -> None:
    ranks, runs = rd.shap_stability()
    c = st.columns(3)
    rho = runs["Spearman Correlation"]
    with c[0]:
        theme.kpi("Bootstrap resamples", f"{len(runs)}", "of the 500 SHAP rows")
    with c[1]:
        theme.kpi("Mean rank correlation", f"{rho.mean():.4f}", f"Spearman ρ · SD {rho.std(ddof=0):.4f}")
    with c[2]:
        theme.kpi("Lowest rank correlation", f"{rho.min():.4f}", "Spearman ρ · worst resample vs full ranking")
    st.write("")
    r = ranks.iloc[::-1].copy()
    r["label"] = r["Feature"].map(lambda n: FEATURE_BY_NAME[n].label)
    fig = go.Figure(go.Scatter(
        x=r["Mean Rank"], y=r["label"], mode="markers",
        marker=dict(size=14, color=theme.VIOLET, line=dict(color="#fff", width=1)),
        error_x=dict(type="data", array=r["Rank Std"], color=theme.CYAN, thickness=2),
        hovertemplate="<b>%{y}</b><br>mean rank %{x:.2f}<extra></extra>"))
    fig.update_layout(title="Rank of each variable across bootstrap resamples (mean ± SD)",
                      xaxis=dict(title="Rank (1 = most important)", dtick=1, range=[0.3, 13.7]))
    theme.chart(fig, height=460)
    st.caption("Notebook step 38: test rows were resampled 100 times and the grouped importance re-ranked. Only "
               "Alcohol intake and Drinking frequency ever swapped places (ranks 8 and 9). The ranking is stable for "
               "this model and sample; stability does not make the associations causal.")
