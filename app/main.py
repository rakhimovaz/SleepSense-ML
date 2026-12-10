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
st.set_page_config(page_title="SleepSense · Understanding Sleep, Powered by Science", page_icon="🌙",
                   layout="wide", initial_sidebar_state="collapsed")
theme.apply_theme()

# (slug, page, short label for the floating navigation bar). The default page's url_path is "",
# so the registry and the CSS keys use these explicit slugs instead.
PAGES = [
    ("home", st.Page(home.render, title="Home", icon=":material/bedtime:", url_path="home", default=True), "SleepSense"),
    ("assessment", st.Page(assessment.render, title="Sleep Assessment", icon=":material/assignment:",
                           url_path="assessment"), "Assessment"),
    ("research", st.Page(research.render, title="Research Lab", icon=":material/science:", url_path="research"),
     "Research Lab"),
    ("explainable-ai", st.Page(xai.render, title="Explainable AI", icon=":material/insights:",
                               url_path="explainable-ai"), "Explainable AI"),
    ("performance", st.Page(performance.render, title="Performance Lab", icon=":material/speed:",
                            url_path="performance"), "Performance"),
    ("about", st.Page(about.render, title="About & Methodology", icon=":material/menu_book:", url_path="about"),
     "Methodology"),
    ("demo", st.Page(demo.render, title="Professor Demo Mode", icon=":material/co_present:", url_path="demo"),
     "Demo Mode"),
]

for slug, page, _ in PAGES:
    ui_nav.PAGES[slug] = page

current = st.navigation([p for _, p, _ in PAGES], position="hidden")
active = next((slug for slug, page, _ in PAGES if page is current or page.url_path == current.url_path), "home")

# Floating pill navigation bar (st.page_link keeps the session, so results survive page changes).
with st.container(key="ss_topnav"):
    cols = st.columns(len(PAGES))
    for col, (slug, page, label) in zip(cols, PAGES):
        with col, st.container(key=f"ss_nav_{slug.replace('-', '_')}"):
            st.page_link(page, label=label, icon=page.icon if slug == "home" else None)
active = active.replace("-", "_")
if active != "home":
    st.markdown(f"<style>.st-key-ss_nav_{active} [data-testid='stPageLink'] a {{ background: linear-gradient(100deg,"
                f" rgba(167,139,250,.95), rgba(34,211,238,.85)); }} .st-key-ss_nav_{active} [data-testid='stPageLink'] "
                f"a p {{ color: #0a0e2c !important; font-weight: 700; }}</style>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown(f'<div style="display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .8rem 0">{theme.logo(40)}'
                '<div><div style="font-weight:750;font-size:1.2rem;color:#fff">SleepSense</div>'
                '<div style="font-size:.8rem;color:#a3a8d6">Understanding Sleep. Powered by Science.</div></div></div>',
                unsafe_allow_html=True)
    st.toggle("Projector mode (larger text)", key="projector_mode")
    st.caption("Research prototype · not a medical device")

current.run()
theme.footer()
