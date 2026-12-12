"""Engineering: architecture, API, benchmarks, stress testing and telemetry."""
from __future__ import annotations

import base64

import streamlit as st

from sleepsense import config
from ui import nav, theme
from views import performance

DOCS = config.ROOT_DIR / "docs"


def svg(name: str, height: int | None = None) -> None:
    path = DOCS / name
    if not path.exists():
        st.warning(f"Missing diagram: docs/{name}")
        return
    b64 = base64.b64encode(path.read_bytes()).decode()
    style = f"max-height:{height}px;" if height else ""
    st.markdown(f'<div style="background:#fff;border-radius:16px;padding:10px;overflow-x:auto">'
                f'<img src="data:image/svg+xml;base64,{b64}" style="width:100%;min-width:720px;{style}" alt="{name}"/></div>',
                unsafe_allow_html=True)


def _box(title: str, text: str, cls: str = "") -> str:
    return f'<div class="ss-node {cls}"><b>{title}</b><span>{text}</span></div>'


def _architecture() -> None:
    theme.section("How the parts fit together",
                  "The website and the API share one core package, so both give the same prediction for the same input.")
    arrow = '<div class="ss-arrow" aria-hidden="true"></div>'
    theme.html(
        '<div class="ss-arch">'
        f'<div class="lane">{_box("Visitor", "web browser")}{arrow}{_box("Website", "Streamlit · port 8501")}{arrow}</div>'
        f'<div class="lane">{_box("Load generator", "sends test requests")}{arrow}'
        f'{_box("Inference API", f"FastAPI · port {config.API_PORT}")}{arrow}</div>'
        '<div class="ss-node hi core"><b>Shared core</b><span>checks the input, runs the model, explains the score</span>'
        f'{_box("Trained model", "logistic regression, loaded from file and never changed")}</div></div>')
    theme.section("What happens to one prediction")
    steps = [("Input", "13 answers"), ("Validate", "ranges and category codes"), ("Prepare", "impute, scale, encode"),
             ("Predict", "logistic regression"), ("Explain", "influence of each input, on the website")]
    theme.html('<div class="ss-flow">' + arrow.join(_box(f"{i}. {t}", b) for i, (t, b) in enumerate(steps, 1)) + "</div>")
    st.caption("If an answer is invalid, the process stops at step 2. The website explains the problem and the API returns "
               "HTTP 422 with the fields to correct.")
    with st.expander("Detailed technical diagrams"):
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


def _api() -> None:
    theme.section("Inference API", "A small local web service that returns the model's output as JSON. The stress test uses it.")
    performance.api_panel()
    st.markdown(
        """
| Request | Purpose | Answer |
|---|---|---|
| `POST /predict` | Validate 13 inputs and run the model | Model score and class, or HTTP 422 with the fields to correct |
| `GET /health` | Check that the service and model are ready | Status and model fingerprint. Also the baseline for the stress test |
| `GET /metrics` | Read the state of the service | Memory, CPU, threads, uptime and request counters |
"""
    )
    st.caption("The API runs on the same computer as the website and is not open to the internet. "
               "Scores are uncalibrated research outputs, not clinical risk.")


def _benchmarks() -> None:
    performance.environment_banner()
    tabs = st.tabs(["Reported results (local)", "Live model benchmark"])
    with tabs[0]:
        performance.reported_results()
    with tabs[1]:
        performance.live_notice()
        performance.benchmark_panel()
    performance.method_notes()


def _stress() -> None:
    theme.section("Stress test", "Sends real requests to the API and adds more parallel clients step by step, until responses "
                                 "become too slow (P95 above the limit) or the tested range ends.")
    performance.live_notice()
    api_ok = performance.api_panel()
    performance.stress_controls(api_ok)
    performance.stress_live()
    performance.method_notes()


def _telemetry() -> None:
    theme.section("Saved telemetry", "Measurements recorded by earlier benchmark and stress-test runs.")
    performance.saved_runs()


SECTIONS = {"Architecture": _architecture, "API": _api, "Benchmarks": _benchmarks, "Stress testing": _stress,
            "Telemetry": _telemetry}


def render() -> None:
    theme.page_header("Engineering", "How SleepSense is built and tested",
                      "The structure of the system, and real measurements of its speed and its limits under load.")
    SECTIONS[nav.sections("engineering_section", list(SECTIONS))]()
