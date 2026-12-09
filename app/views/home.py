from __future__ import annotations

import streamlit as st

from sleepsense import research_data
from ui import nav, theme


def render() -> None:
    left, right = st.columns([1.35, 1], vertical_alignment="center")
    with left:
        theme.html(f"""<div class="ss-hero">
            <div style="display:flex;align-items:center;gap:.7rem">{theme.logo(54)}
              <span class="ss-eyebrow">Central Asian University · Research prototype</span></div>
            <h1>SleepSense</h1>
            <div class="tag">The Science of a Better Night</div>
            <p class="lead">Can routine health check-up and lifestyle data predict <b>non-restorative sleep</b>
            one year later? SleepSense applies an interpretable machine-learning model, trained and tested on
            49,483 Japanese check-up records of adults aged 41-74, and reports how well it works and where it falls short.</p>
            </div>""")
        b1, b2, _ = st.columns([1, 1, 1.2])
        if b1.button("Start Assessment", type="primary", use_container_width=True):
            nav.go("assessment")
        if b2.button("Explore Research", use_container_width=True):
            nav.go("research")
    with right:
        st.markdown('<div class="ss-moon-wrap"><div class="ss-moon"></div></div>', unsafe_allow_html=True)

    st.write("")
    try:
        s = research_data.dataset_summary()
        mc = research_data.load("model_comparison.csv").set_index("Model")
        cols = st.columns(4)
        with cols[0]:
            theme.kpi("Records", f"{int(s['Total records']):,}", "check-up participants")
        with cols[1]:
            theme.kpi("NRS prevalence", f"{float(s['Class 1 share (%)']):.1f}%", "class 1 in 2015")
        with cols[2]:
            theme.kpi("Input features", s["Model features"], "health + lifestyle (2014)")
        with cols[3]:
            theme.kpi("Test ROC-AUC", f"{mc.loc['Logistic Regression', 'ROC-AUC']:.3f}",
                      f"baseline {mc.loc['Baseline', 'ROC-AUC']:.3f} · n = {int(s['Testing samples']):,}")
    except research_data.MissingResearchFile as exc:
        st.warning(str(exc))

    st.subheader("How SleepSense works")
    c = st.columns(4)
    steps = [
        ("1 · Enter 2014 data", "Age, gender, BMI, blood pressure, glucose, HbA1c and six lifestyle habits."),
        ("2 · Validate", "Every value is checked against the model's schema and plausible ranges."),
        ("3 · Predict", "The team's trained logistic-regression pipeline scores the profile."),
        ("4 · Explain", "Each feature's contribution to the score is shown, along with the model's limits."),
    ]
    for col, (t, b) in zip(c, steps):
        with col:
            theme.card(t, b)

    st.write("")
    theme.disclaimer()

