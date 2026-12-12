"""Sleep Assessment: three guided steps -> real model prediction -> plain-language explanation.

The steps only change how the 13 inputs are asked. Names, category codes, validation and prediction come unchanged from
sleepsense.schema, sleepsense.validation and sleepsense.inference.
"""
from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import html as script_html

from sleepsense import research_data
from sleepsense.explain import explain
from sleepsense.inference import ModelLoadError, get_service
from sleepsense.schema import DEMO_PROFILE, FEATURE_BY_NAME, FEATURE_ORDER, FEATURES
from sleepsense.validation import ValidationError, validate_input
from ui import theme

KEY = "f_"  # session-state prefix for form widgets
VALUES = "assessment_values"  # answers kept across steps and pages (Streamlit drops the state of hidden widgets)
STEP = "assessment_step"
CHECK = "assessment_check"  # step whose errors are shown

STEPS = [
    ("About You", "Demographic", "Two basic facts about the person in the profile."),
    ("Health Information", "Health", "These numbers come from a routine health check-up. Copy them from the report; "
                                     "please do not guess."),
    ("Lifestyle Habits", "Lifestyle", "Choose the answer that fits best. All six are needed."),
]

# Everyday wording: question and explanation. Codes and their meaning stay those of sleepsense.schema.
QUESTIONS: dict[str, tuple[str, str]] = {
    "gender": ("Gender", "As recorded at the health check-up. The dataset has only these two categories."),
    "2014Age": ("Age", "The model was trained on adults aged 41 to 74, so other ages are not accepted."),
    "2014BMI": ("Body mass index (BMI)", "Weight in kilograms divided by height in metres squared. "
                                         "Example: 60 kg and 1.65 m gives 22.0."),
    "2014SBP": ("Systolic blood pressure", "The higher (first) number of a blood pressure reading, such as 124 in 124/78."),
    "2014DBP": ("Diastolic blood pressure", "The lower (second) number of a blood pressure reading, such as 78 in 124/78."),
    "2014FPG": ("Fasting plasma glucose", "Blood sugar measured after a period without food, usually overnight. "
                                          "Leave it blank if you do not have it."),
    "2014HbA1c": ("HbA1c", "A blood test that reflects average blood sugar over roughly the past two to three months. "
                           "Leave it blank if you do not have it."),
    "2014smoking": ("Is there a smoking habit?", ""),
    "2014EX": ("Is there an exercise habit?", ""),
    "2014PA": ("Is there a physical activity habit?", "The check-up questionnaire asks about this separately from exercise."),
    "2014meals": ("Is there a habit of eating close to bedtime?", ""),
    "2014DF": ("How often is alcohol consumed?", ""),
    "2014AI": ("How much alcohol on a drinking day?", "The model needs an answer even if alcohol is rarely consumed."),
}
# Same meaning as the codebook labels, easier to read. The stored value is always the dataset code.
PLAIN = {"Present": "Yes", "Absent": "No", "< 1 glass": "Less than 1 glass", "1-2 glasses": "1–2 glasses",
         "2-3 glasses": "2–3 glasses", "≥ 3 glasses": "3 glasses or more"}


# =============================================================================== answers and steps
def _values() -> dict[str, Any]:
    return st.session_state.setdefault(VALUES, {name: None for name in FEATURE_ORDER})


def _store(name: str) -> None:
    _values()[name] = st.session_state.get(KEY + name)


def _set_all(values: dict[str, Any]) -> None:
    st.session_state[VALUES] = {name: values.get(name) for name in FEATURE_ORDER}
    for name in FEATURE_ORDER:  # widgets read the stored answers again when their step is drawn (see _widget)
        st.session_state.pop(KEY + name, None)
    st.session_state.pop("assessment_result", None)
    st.session_state.pop(CHECK, None)


def _reset() -> None:
    _set_all({})
    _go(1)


def _load_demo() -> None:
    _set_all(dict(DEMO_PROFILE))


def _go(step: int) -> None:
    st.session_state[STEP] = step
    st.session_state["assessment_moves"] = st.session_state.get("assessment_moves", 0) + 1
    st.session_state["assessment_to_top"] = True
    st.session_state.pop(CHECK, None)


def _step_features(step: int) -> list:
    return [f for f in FEATURES if f.group == STEPS[step - 1][1]]


def step_errors(step: int, values: dict[str, Any]) -> dict[str, str]:
    """Errors of one step in plain words. The rules are those of validate_input; only the wording is simplified."""
    try:
        validate_input(values)
        return {}
    except ValidationError as exc:
        raw = exc.errors
    out = {}
    for spec in _step_features(step):
        if spec.name not in raw:
            continue
        value = values.get(spec.name)
        if value is None:
            out[spec.name] = "Please enter a value." if spec.kind == "numeric" else "Please choose an answer."
        elif spec.kind == "numeric" and not spec.min_value <= value <= spec.max_value:
            out[spec.name] = f"Please enter a number between {spec.min_value:g} and {spec.max_value:g} {spec.unit}."
        elif spec.name == "2014SBP":
            out[spec.name] = "The systolic (higher) number must be greater than the diastolic (lower) number."
        else:
            out[spec.name] = raw[spec.name]
    return out


def _next(step: int) -> None:
    for spec in _step_features(step):
        _store(spec.name)
    if step_errors(step, _values()):
        st.session_state[CHECK] = step
        return
    if step == len(STEPS):
        st.session_state["assessment_result"] = run_prediction(dict(_values()))
    _go(step + 1)


# =============================================================================== prediction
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
    """Plain-language result first; technical details on request. `compact` is the short version for Demo Mode."""
    if "fatal" in result:
        st.error(result["fatal"])
        return
    if "errors" in result:
        st.error("Please correct these answers:")
        for field, msg in result["errors"].items():
            st.markdown(f"- **{QUESTIONS[field][0] if field in QUESTIONS else field}** {msg}")
        return

    pred, expl = result["prediction"], result["explanation"]
    flagged = pred.predicted_class == 1
    meaning = (
        "Non-restorative sleep means waking up feeling unrefreshed. To the model, this profile looks "
        + ("more like the people who reported it one year after their check-up than like those who did not."
           if flagged else "more like the people who did not report it one year after their check-up."))
    theme.html(f"""<div class="ss-result"><span class="ss-eyebrow">Experimental research output</span>
        <div class="cls" style="color:{theme.PINK if flagged else theme.CYAN}">{theme.esc(pred.class_name)}</div>
        <p>{meaning} It is not a diagnosis and says nothing certain about a person's sleep.</p></div>""")
    for w in pred.warnings:
        st.info(w)

    _factors(expl)
    if not compact:
        _limitations()
    with st.expander("Advanced Model Details"):
        _advanced(pred, expl, compact)


def _factors(expl, top: int = 3) -> None:
    theme.section("What influenced the model's score",
                  "Each answer is compared with a reference profile: average measurements and the most common habits. "
                  "Longer bars mean a stronger influence on the score.")
    t = expl.table  # sorted by absolute contribution, largest first
    largest = float(t["contribution"].abs().max()) or 1.0
    groups = [("Moved the score up", "toward “predicted”", t[t["contribution"] > 0], theme.PINK),
              ("Moved the score down", "toward “not predicted”", t[t["contribution"] < 0], theme.CYAN)]
    for col, (title, direction, rows, color) in zip(st.columns(2), groups):
        items = "".join(
            f'<li><div class="f"><span>{theme.esc(r.label)}</span><b>{theme.esc(PLAIN.get(r.value_text, r.value_text))}</b></div>'
            f'<div class="b"><i style="width:{max(2.0, 100 * abs(r.contribution) / largest):.0f}%;background:{color}"></i>'
            f'</div></li>' for r in rows.head(top).itertuples())
        with col:
            theme.html(f'<div class="ss-card compact ss-factors"><h4>{title} <span>{direction}</span></h4>'
                       f'<ul>{items or "<li>No answer moved it this way.</li>"}</ul></div>')
    st.caption("These are patterns the model learned from data. They are not causes, and changing a habit is not shown to "
               "change anyone's sleep.")


def _limitations() -> None:
    theme.section("How far can this be trusted?")
    items = [
        "**It is not medical advice.** SleepSense is a research prototype and cannot diagnose or assess a person's sleep.",
        "**It has not been tested elsewhere.** The model was trained on one dataset of Japanese adults aged 41–74 and has "
        "no external validation.",
        "**The outcome label is not independently verified.** The code meanings follow the dataset's documentation, but our "
        "exported model file still marks this mapping as unverified.",
    ]
    try:
        mc = research_data.load("model_comparison.csv").set_index("Model").loc["Logistic Regression"]
        items.insert(1, f"**It is often wrong.** On {int(research_data.dataset_summary()['Testing samples']):,} test records, "
                        f"only {mc['Precision']:.0%} of the profiles it flagged had reported non-restorative sleep, and it "
                        f"missed {1 - mc['Recall']:.0%} of those who had.")
    except research_data.MissingResearchFile as exc:
        st.warning(str(exc))
    st.markdown("\n".join(f"- {i}" for i in items))


def _advanced(pred, expl, compact: bool) -> None:
    c1, c2 = st.columns([1, 1])
    with c1:
        k1, k2 = st.columns(2)
        with k1:
            theme.kpi("Model score", f"{pred.probability:.3f}", "uncalibrated, not a risk")
            st.write("")
            theme.kpi("Log-odds", f"{pred.logit:+.3f}", f"reference {expl.reference_logit:+.3f}")
        with k2:
            theme.kpi("Threshold", f"{pred.decision_threshold:.2f}", "predicted if the score is above")
            st.write("")
            theme.kpi("Inference time", f"{pred.latency_ms:.1f} ms", "measured for this prediction")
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
    contribution_chart(expl)
    st.caption("Bars show each feature's exact contribution to the model's log-odds, compared with a reference "
               "profile (training mean for measurements, most common answer for habits). Positive bars push the "
               "score toward 'NRS predicted'. These are associations learned by the model, not causes.")
    if not compact:
        _interpretation(pred)


def contribution_chart(expl) -> None:
    t = expl.table.iloc[::-1]
    colors = [theme.PINK if v > 0 else theme.CYAN for v in t["contribution"]]
    fig = go.Figure(go.Bar(
        x=t["contribution"], y=t["label"], orientation="h", marker_color=colors,
        customdata=t[["value_text", "reference_text"]].to_numpy(),
        hovertemplate="<b>%{y}</b><br>This profile: %{customdata[0]}<br>Reference: %{customdata[1]}"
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
    meta = research_data.model_metadata()
    st.markdown("**Model limitations recorded with the exported model**\n"
                + "\n".join(f"- {item}." for item in meta.get("limitations", [])))
    st.caption(f"From models/model_metadata.json. The decision threshold is fixed at {meta['default_threshold']:.2f}; "
               f"the experimental F1-optimal threshold ({meta['experimental_optimized_threshold']:.2f}, training CV) "
               "is reported under Research but not used.")


# =============================================================================== guided form
def _progress(step: int) -> None:
    names = [name for name, _, _ in STEPS] + ["Result"]
    cells = "".join(
        f'<li class="{"now" if i == step else "done" if i < step else ""}"{" aria-current=step" if i == step else ""}>'
        f'<span>{"✓" if i < step else i if i < len(names) else "★"}</span>{name}</li>' for i, name in enumerate(names, 1))
    theme.html(f'<ol class="ss-progress" aria-label="Assessment progress">{cells}</ol>')


def _widget(spec, error: str | None) -> None:
    key, values = KEY + spec.name, _values()
    if key not in st.session_state:  # first draw of this step: restore the stored answer, so the browser shows it
        st.session_state[key] = values[spec.name]
    question, text = QUESTIONS[spec.name]
    label = question + (f" ({spec.unit})" if spec.unit else "") + ("" if spec.required else " · optional")
    source = f"Model input: {spec.name}."
    if spec.kind == "numeric":
        is_int = float(spec.step).is_integer()
        # No min/max on the widget: the browser would refuse the number silently. step_errors explains it instead.
        st.number_input(label, key=key, value=None, on_change=_store, args=(spec.name,),
                        step=int(spec.step) if is_int else float(spec.step), format="%d" if is_int else "%.1f",
                        placeholder="Enter a number", help=f"{source} {spec.unit_note}".strip())
    else:
        codes = ", ".join(f"{c} = {m}" for c, m in sorted(spec.choices.items()))
        st.radio(label, options=sorted(spec.choices), key=key, index=None, horizontal=True, on_change=_store,
                 args=(spec.name,), format_func=lambda c, s=spec: PLAIN.get(s.choices[c], s.choices[c]),
                 help=f"{source} Dataset codes: {codes}.")
    if error:
        theme.html(f'<p class="ss-field-error" role="alert">{theme.esc(error)}</p>')
    elif text:
        st.caption(text)


def _form(step: int) -> None:
    title, _, lead = STEPS[step - 1]
    is_demo = _values() == DEMO_PROFILE
    with st.container(key="ss_form"):
        head, action = st.columns([2.4, 1], vertical_alignment="center")
        with head:
            theme.html(f'<h2 class="ss-form-title">Step {step} of {len(STEPS)}: {title}</h2><p class="ss-form-lead">{lead}</p>')
        if is_demo:
            action.markdown('<span class="ss-pill cyan">Example profile loaded · not a real person</span>',
                            unsafe_allow_html=True)
        elif step == 1:  # only here: in a later step it would replace answers the user can no longer see
            action.button("Load example profile", on_click=_load_demo, use_container_width=True, key="load_example",
                          help="Fills all three steps with an invented example. It is not a real person.")
        errors = step_errors(step, _values()) if st.session_state.get(CHECK) == step else {}
        specs = _step_features(step)
        if len(specs) % 2:  # an odd first question gets its own row, so related measurements stay side by side
            with st.columns(2, gap="large")[0]:
                _widget(specs[0], errors.get(specs[0].name))
            specs = specs[1:]
        for i in range(0, len(specs), 2):
            for col, spec in zip(st.columns(2, gap="large"), specs[i:i + 2]):
                with col:
                    _widget(spec, errors.get(spec.name))
        if step == 2:
            st.caption("The dataset does not state its measurement units. The units shown are the usual ones for Japanese "
                       "check-ups. If an optional value is blank, the model uses the middle value of its training data, "
                       "and the result says so.")
        if errors:
            st.error("Please check the marked answers before you continue.")
        back, _, nxt = st.columns([1, 1.4, 1])
        if step > 1:
            back.button("Back", on_click=_go, args=(step - 1,), use_container_width=True, key=f"back_{step}")
        nxt.button("See the result" if step == len(STEPS) else "Next", type="primary", on_click=_next, args=(step,),
                   use_container_width=True, key=f"next_{step}")


def _scroll_to_top() -> None:
    """Start a new step at the top. Without this, phones keep the old scroll position and open a step halfway down."""
    if st.session_state.pop("assessment_to_top", False):
        # The counter makes the script new each time, so the browser runs it again. It repeats briefly because the page is
        # still being redrawn when the first call runs.
        script_html(f"<script>/* move {st.session_state['assessment_moves']} */ const top_ = () => {{ "
                    "const m = window.parent.document.querySelector('[data-testid=\"stMain\"]'); "
                    "if (m) m.scrollTo({top: 0, behavior: 'instant'}); };"
                    "[0, 100, 250, 500, 800].forEach(t => setTimeout(top_, t));</script>", height=0)


def _answers(values: dict[str, Any]) -> None:
    with st.expander("Answers used for this result"):
        rows = []
        for name in FEATURE_ORDER:
            spec, v = FEATURE_BY_NAME[name], values[name]
            shown = "Not given" if v is None else (
                PLAIN.get(spec.choices[int(v)], spec.choices[int(v)]) if spec.kind == "categorical" else f"{v:g} {spec.unit}")
            rows.append({"Input": spec.label, "Answer": shown})
        st.dataframe(rows, hide_index=True, use_container_width=True)


def render() -> None:
    theme.page_header("Sleep Assessment", "Explore a prediction",
                      "Answer 13 questions in three short steps. The model then estimates whether a person with this profile "
                      "would report waking up unrefreshed one year later.")
    step = st.session_state.setdefault(STEP, 1)
    result = st.session_state.get("assessment_result")
    if step > len(STEPS) and not result:
        step = st.session_state[STEP] = 1
    _progress(step)
    if step <= len(STEPS):
        _form(step)
        _scroll_to_top()
        theme.disclaimer("For research and education only. This is not a medical test. Answers stay in this browser session "
                         "and are not saved.")
        return
    render_result(result)
    if "values" in result:
        _answers(result["values"])
    a, b, _ = st.columns([1, 1, 1.4])
    a.button("Edit answers", on_click=_go, args=(1,), use_container_width=True, key="edit_answers")
    b.button("Start over", on_click=_reset, use_container_width=True, key="start_over")
    _scroll_to_top()
