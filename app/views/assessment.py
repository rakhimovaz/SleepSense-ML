"""Sleep Assessment: 13-feature form -> real model prediction -> explanation."""
from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from sleepsense import research_data
from sleepsense.explain import explain
from sleepsense.inference import ModelLoadError, get_service
from sleepsense.schema import DEMO_PROFILE, FEATURE_ORDER, FEATURES
from sleepsense.validation import ValidationError, validate_input
from ui import theme

KEY = "f_"  # session-state prefix for form widgets


def _reset() -> None:
    for name in FEATURE_ORDER:
        st.session_state[KEY + name] = None
    st.session_state.pop("assessment_result", None)
    st.session_state["assessment_is_demo"] = False


def _load_demo() -> None:
    for name, value in DEMO_PROFILE.items():
        st.session_state[KEY + name] = value
    st.session_state["assessment_is_demo"] = True


def run_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate + predict + explain. Returns a result dict or an 'errors' dict. Never raises on bad input."""
    try:
        service = get_service()
    except ModelLoadError as exc:
        return {"fatal": f"The model could not be loaded: {exc}"}
    try:
        item = validate_input(payload)
    except ValidationError as exc:
        return {"errors": exc.errors}
    pred = service.predict_validated(item)
    return {"prediction": pred, "explanation": explain(service, item), "values": item.values}


def render_result(result: dict[str, Any], compact: bool = False) -> None:
    if "fatal" in result:
        st.error(result["fatal"])
        return
    if "errors" in result:
        st.error("Please correct the highlighted inputs:")
        labels = {f.name: f.label for f in FEATURES}
        for field, msg in result["errors"].items():
            st.markdown(f"- **{labels.get(field, field)}** {msg}")
        return

    pred, expl = result["prediction"], result["explanation"]
    c1, c2 = st.columns([1.1, 1])
    with c1:
        color = theme.PINK if pred.predicted_class == 1 else theme.CYAN
        theme.html(f"""<div class="ss-result">
            <span class="ss-eyebrow">Predicted class · threshold {pred.decision_threshold:.2f}</span>
            <div class="cls" style="color:{color};margin-top:.6rem">{theme.esc(pred.class_name)}</div>
            <p style="margin:.4rem 0 0 0;color:#d9d6ff">Model score <b>{pred.probability:.3f}</b>
            &nbsp;·&nbsp; log-odds {pred.logit:+.3f} &nbsp;·&nbsp; inference {pred.latency_ms:.1f} ms</p>
            </div>""")
        for w in pred.warnings:
            st.info(w)
        if not compact:
            _interpretation(pred)
    with c2:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=pred.probability,
            number=dict(valueformat=".3f", font=dict(size=40)),
            gauge=dict(axis=dict(range=[0, 1], tickformat=".1f"), bar=dict(color=theme.VIOLET, thickness=0.28),
                       bgcolor="rgba(255,255,255,0.03)", borderwidth=0,
                       threshold=dict(line=dict(color=theme.CYAN, width=3), thickness=0.85,
                                      value=pred.decision_threshold),
                       steps=[dict(range=[0, 1], color="rgba(167,139,250,0.08)")]),
            title=dict(text="Uncalibrated model score (cyan = 0.5 threshold)", font=dict(size=14)),
        ))
        theme.chart(fig, height=260)

    theme.section("Why did the model give this score?")
    contribution_chart(expl)
    st.caption("Bars show each feature's exact contribution to the model's log-odds, compared with a reference "
               "profile (training mean for measurements, most common answer for habits). Positive bars push the "
               "score toward 'NRS predicted'. These are associations learned by the model, not causes.")


def contribution_chart(expl) -> None:
    t = expl.table.iloc[::-1]
    colors = [theme.PINK if v > 0 else theme.CYAN for v in t["contribution"]]
    fig = go.Figure(go.Bar(
        x=t["contribution"], y=t["label"], orientation="h", marker_color=colors,
        customdata=t[["value_text", "reference_text"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>Your value: %{customdata[0]}<br>Reference: %{customdata[1]}"
                      "<br>Contribution: %{x:+.4f} log-odds<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Contribution to log-odds (vs reference profile)",
                      title=f"Reference log-odds {expl.reference_logit:+.3f} → this profile {expl.logit:+.3f}")
    theme.chart(fig, height=440)


def _interpretation(pred) -> None:
    try:
        mc = research_data.load("model_comparison.csv").set_index("Model").loc["Logistic Regression"]
        s = research_data.dataset_summary()
        st.markdown(
            f"""
**How to read this.** The model was trained with *balanced class weights*, so its scores cluster around 0.5 and
are **not** the probability of having non-restorative sleep (the observed rate in the data is {float(s['Class 1 share (%)']):.1f}%).
A score above 0.5 means the profile looks more like the NRS group *to this model*.

On the held-out test set (n = {int(s['Testing samples']):,}) the model found **{mc['Recall']:.1%}** of true NRS cases,
but only **{mc['Precision']:.1%}** of its positive predictions were correct (ROC-AUC {mc['ROC-AUC']:.3f}).
A single prediction is therefore weak evidence.
"""
        )
    except research_data.MissingResearchFile as exc:
        st.warning(str(exc))
    with st.expander("Model limitations"):
        meta = research_data.model_metadata()
        st.markdown("\n".join(f"- {item}." for item in meta.get("limitations", [])))
        st.caption(f"From models/model_metadata.json. The decision threshold is fixed at {meta['default_threshold']:.2f}; "
                   f"the experimental F1-optimal threshold ({meta['experimental_optimized_threshold']:.2f}, training CV) "
                   "is reported in the Research Lab but not used.")


def render_form() -> dict[str, Any] | None:
    """Draws the grouped form. Returns the payload when Predict is pressed, else None."""
    b1, b2, b3 = st.columns([1, 1, 3])
    b1.button("Load demo profile", on_click=_load_demo, use_container_width=True,
              help="Fills the form with a clearly synthetic example (not a real person).")
    b2.button("Reset", on_click=_reset, use_container_width=True)
    if st.session_state.get("assessment_is_demo"):
        b3.markdown('<span class="ss-pill">Synthetic demo profile loaded</span>', unsafe_allow_html=True)

    with st.form("assessment_form", border=True):
        groups = {"Demographic": "Demographic", "Health": "Health measurements (2014)",
                  "Lifestyle": "Lifestyle habits (2014)"}
        for group, title in groups.items():
            st.markdown(f"##### {title}")
            specs = [f for f in FEATURES if f.group == group]
            cols = st.columns(3)
            for i, spec in enumerate(specs):
                with cols[i % 3]:
                    _widget(spec)
        st.caption("Measurement units are not stated in the source codebook; shown units are inferred. "
                   "Fields marked optional may be left blank. Values outside the training data range are accepted "
                   "with a warning (models/input_schema.json).")
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)
    if submitted:
        return {name: st.session_state.get(KEY + name) for name in FEATURE_ORDER}
    return None


def _widget(spec) -> None:
    # Initialise once via session state so Load demo / Reset can set values without widget warnings.
    st.session_state.setdefault(KEY + spec.name, None)
    label = spec.label + ("" if spec.required else " (optional)")
    help_text = spec.help + (f" {spec.unit_note}" if spec.unit_note else "")
    if spec.kind == "numeric":
        is_int = float(spec.step).is_integer()
        st.number_input(
            f"{label} [{spec.unit}]", key=KEY + spec.name,
            min_value=int(spec.min_value) if is_int else float(spec.min_value),
            max_value=int(spec.max_value) if is_int else float(spec.max_value),
            step=int(spec.step) if is_int else float(spec.step), placeholder="Enter value", help=help_text,
            format="%d" if is_int else "%.1f",
        )
    else:
        st.selectbox(label, options=sorted(spec.choices), key=KEY + spec.name,
                     format_func=lambda c, s=spec: f"{s.choices[c]}  (code {c})",
                     placeholder="Select…", help=help_text)


def render() -> None:
    theme.page_header("Sleep Assessment", "Assess a profile",
                      "Enter the 13 variables the model was trained on. The form uses the exact feature names, "
                      "order and category codes of the trained pipeline.")
    theme.disclaimer()
    st.write("")
    payload = render_form()
    if payload is not None:
        st.session_state["assessment_result"] = run_prediction(payload)
    if "assessment_result" in st.session_state:
        st.write("")
        render_result(st.session_state["assessment_result"])
