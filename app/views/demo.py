"""Professor Demo Mode: a guided seven-step walkthrough of the whole system."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from sleepsense import research_data as rd
from sleepsense.schema import DEMO_PROFILE, FEATURE_BY_NAME
from ui import theme
from views import performance, research, xai
from views.assessment import contribution_chart, render_result, run_prediction

STEPS = [
    ("Introduce", "≈ 40 s"), ("Load profile", "≈ 30 s"), ("Predict", "≈ 30 s"), ("Explain", "≈ 60 s"),
    ("Models & SHAP", "≈ 90 s"), ("Stress test", "≈ 3 min"), ("Telemetry", "≈ 1 min"),
]


def _progress(cur: int) -> None:
    cells = []
    for i, (name, t) in enumerate(STEPS, 1):
        cls = "now" if i == cur else ("done" if i < cur else "")
        cells.append(f'<div class="ss-step {cls}">{i}. {name}<br><span style="opacity:.75">{t}</span></div>')
    st.markdown(f'<div class="ss-steps">{"".join(cells)}</div>', unsafe_allow_html=True)
    st.progress(cur / len(STEPS))


def _nav(cur: int, where: str) -> None:
    a, b, c = st.columns([1, 1, 3])
    if a.button("← Back", disabled=cur == 1, use_container_width=True, key=f"back_{where}"):
        st.session_state["demo_step"] = cur - 1
        st.rerun()
    if b.button("Next →" if cur < len(STEPS) else "Restart", type="primary", use_container_width=True,
                key=f"next_{where}"):
        st.session_state["demo_step"] = cur + 1 if cur < len(STEPS) else 1
        st.rerun()


def render() -> None:
    cur = st.session_state.setdefault("demo_step", 1)
    st.markdown('<div class="ss-eyebrow">Professor Demo Mode</div>', unsafe_allow_html=True)
    st.title(f"Step {cur} · {STEPS[cur - 1][0]}")
    _progress(cur)
    _nav(cur, "top")
    st.write("")
    [_s1, _s2, _s3, _s4, _s5, _s6, _s7][cur - 1]()


def _s1() -> None:
    left, right = st.columns([1.4, 1], vertical_alignment="center")
    with left:
        theme.html(f"""<div class="ss-hero"><div style="display:flex;gap:.7rem;align-items:center">{theme.logo(60)}
            <span class="ss-eyebrow">The Science of a Better Night</span></div><h1>SleepSense</h1>
            <p class="lead"><b>Problem:</b> can routine check-up and lifestyle data from 2014 predict non-restorative
            sleep in 2015? <br><b>Approach:</b> interpretable logistic regression vs. Random Forest, XGBoost and a
            majority baseline on 49,483 adults aged 41-74.<br><b>System:</b> Streamlit UI + FastAPI inference service,
            with an automated testing, benchmarking and stress-testing harness.</p></div>""")
    with right:
        st.markdown('<div class="ss-moon-wrap"><div class="ss-moon"></div></div>', unsafe_allow_html=True)
    theme.disclaimer()


def _s2() -> None:
    st.markdown("A **synthetic** profile, invented for the demo and not a real participant. It uses the model's 13 "
                "inputs with the official Dryad category codes.")
    rows = []
    for k, v in DEMO_PROFILE.items():
        spec = FEATURE_BY_NAME[k]
        shown = spec.choices[v] if spec.kind == "categorical" else f"{v:g} {spec.unit}"
        rows.append({"Group": spec.group, "Feature": spec.label, "Model column": k, "Value": shown,
                     "Raw code / number": v})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=490)
    st.session_state["demo_profile_loaded"] = True


def _s3() -> None:
    if st.button("Run real ML prediction", type="primary"):
        st.session_state["demo_result"] = run_prediction(dict(DEMO_PROFILE))
    res = st.session_state.get("demo_result")
    if res:
        render_result(res, compact=True)
        st.caption("Computed live by the exported scikit-learn pipeline (models/sleepsense_model.joblib).")


def _s4() -> None:
    res = st.session_state.get("demo_result") or run_prediction(dict(DEMO_PROFILE))
    st.session_state["demo_result"] = res
    if "prediction" not in res:
        render_result(res)
        return
    p = res["prediction"]
    mc = rd.load("model_comparison.csv").set_index("Model").loc["Logistic Regression"]
    c1, c2, c3 = st.columns(3)
    with c1:
        theme.kpi("Model score", f"{p.probability:.3f}", "uncalibrated · threshold 0.5")
    with c2:
        theme.kpi("Test recall", f"{mc['Recall']:.1%}", "of real NRS cases detected")
    with c3:
        theme.kpi("Test precision", f"{mc['Precision']:.1%}", "of positive predictions correct")
    contribution_chart(res["explanation"])
    st.markdown("**Say:** the score is a ranking signal, not a probability of disease. Balanced class weights centre it "
                "near 0.5. Bars show exactly how each input moved this score, and they are associations, not causes.")


def _s5() -> None:
    a, b = st.columns([1.15, 1])
    with a:
        research.model_comparison_chart("test")
    with b:
        xai.grouped_shap_chart(height=420)
    c = st.columns(2)
    with c[0]:
        research.confusion_heatmap("Logistic Regression", height=260)
    with c[1]:
        research.confusion_heatmap("Baseline", height=260)
    st.markdown("**Say:** the baseline is 87.7% accurate but detects 0 NRS cases. Logistic regression gives up accuracy "
                "to detect 57.7% of cases. Exercise, physical activity, age and meals near bedtime matter most.")


def _s6() -> None:
    st.markdown("A **live** stepped load test against the real HTTP API. Concurrency doubles each level until the "
                "SLO breaks or the range ends. Every request is timed and logged.")
    api_ok = performance.api_panel()
    performance.stress_controls(api_ok, compact=True)
    performance.stress_live()


def _s7() -> None:
    runner = st.session_state.get("stress_runner")
    if runner is None:
        st.info("Run the stress test in step 6 first.")
        return
    lv = runner.summaries()
    if len(lv):
        st.markdown("##### Per-level telemetry (from this run)")
        st.dataframe(lv[["phase", "concurrency", "n_requests", "n_ok", "n_rejected_as_expected", "n_errors",
                         "throughput_rps", "mean_ms", "p95_ms", "p99_ms", "server_rss_mb_max", "slo_breached",
                         "breach_reason"]].round(2), hide_index=True, use_container_width=True)
    st.success(runner.message or "Run in progress…")
    if runner.recovery:
        st.markdown(f"**Recovery after load:** {'✅ recovered' if runner.recovery['recovered'] else '❌ not recovered'}"
                    f" (P95 {runner.recovery['p95_ms']:.1f} ms, errors {runner.recovery['errors']}).")
    if runner.done:
        rec = runner.records()
        st.download_button("Download Telemetry CSV (every request)", rec.to_csv(index=False),
                           f"stress_requests_{runner.run_id}.csv", "text/csv", type="primary")
        st.caption(f"Saved to results/ as stress_*_{runner.run_id}.csv with environment metadata (JSON).")
