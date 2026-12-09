"""SleepSense Streamlit entry point.

Run from the repository root:   streamlit run app/main.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "app"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

from sleepsense.logging_setup import setup_logging  # noqa: E402
from ui import nav as ui_nav  # noqa: E402
from ui import theme  # noqa: E402
from views import about, assessment, demo, home, performance, research, xai  # noqa: E402

setup_logging()
st.set_page_config(page_title="SleepSense · The Science of a Better Night", page_icon="🌙",
                   layout="wide", initial_sidebar_state="expanded")
theme.apply_theme()

pages = {
    "SleepSense": [
        st.Page(home.render, title="Home", icon=":material/bedtime:", url_path="home", default=True),
        st.Page(assessment.render, title="Sleep Assessment", icon=":material/assignment:", url_path="assessment"),
    ],
    "Research": [
        st.Page(research.render, title="Research Lab", icon=":material/science:", url_path="research"),
        st.Page(xai.render, title="Explainable AI", icon=":material/insights:", url_path="explainable-ai"),
        st.Page(performance.render, title="Performance Lab", icon=":material/speed:", url_path="performance"),
        st.Page(about.render, title="About & Methodology", icon=":material/menu_book:", url_path="about"),
    ],
    "Defense": [
        st.Page(demo.render, title="Professor Demo Mode", icon=":material/co_present:", url_path="demo"),
    ],
}

with st.sidebar:
    st.markdown(f'<div style="display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .6rem 0">{theme.logo(40)}'
                '<div><div style="font-weight:750;font-size:1.25rem;color:#fff">SleepSense</div>'
                '<div style="font-size:.8rem;color:#9ca3c9">The Science of a Better Night</div></div></div>',
                unsafe_allow_html=True)

for group in pages.values():
    for page in group:
        ui_nav.PAGES[page.url_path] = page

nav = st.navigation(pages)

with st.sidebar:
    st.toggle("Projector mode (larger text)", key="projector_mode")
    st.caption("Research prototype · not a medical device")

nav.run()
