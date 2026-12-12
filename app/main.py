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


def _reload_changed_code() -> None:
    """Reload project modules whose files changed since they were loaded.

    Streamlit does not reliably hot-reload helper modules (src/sleepsense, app/ui, app/views). After a git push,
    Streamlit Community Cloud re-runs the app in the same process, so old code (styles included) would otherwise stay
    active until someone reboots the app. Core modules are reloaded in dependency order; app modules are re-imported.
    """
    import importlib

    import sleepsense

    order = ["config", "logging_setup", "schema", "validation", "inference", "explain", "research_data", "perf", "api"]
    pkg_dir = Path(sleepsense.__file__).parent
    core = {n: (pkg_dir / f"{n}.py").stat().st_mtime_ns for n in order if (pkg_dir / f"{n}.py").exists()}
    app_files = {str(f.relative_to(ROOT)): f.stat().st_mtime_ns
                 for d in ("ui", "views") for f in (ROOT / "app" / d).glob("*.py")}
    stamp = {"core": core, "app": app_files}
    old = getattr(sleepsense, "_ss_loaded_stamp", None)
    if old == stamp:
        return
    if old is not None:  # not the first run of this process: something changed
        if old.get("core") != core:
            for name in order:
                mod = sys.modules.get(f"sleepsense.{name}")
                if mod is not None:
                    importlib.reload(mod)
            st.cache_resource.clear()
        for name in [m for m in sys.modules if m.split(".")[0] in ("ui", "views")]:
            del sys.modules[name]
    sleepsense._ss_loaded_stamp = stamp


# The first deployment of this guard meets modules loaded by older code; mark them stale once per process.
import sleepsense as _ss  # noqa: E402

if not hasattr(_ss, "_ss_loaded_stamp") and "sleepsense.config" in sys.modules and not hasattr(
        sys.modules["sleepsense.config"], "INPUT_SCHEMA_PATH"):
    _ss._ss_loaded_stamp = {}
elif isinstance(getattr(_ss, "_ss_loaded_stamp", None), dict) and "app" not in _ss._ss_loaded_stamp:
    _ss._ss_loaded_stamp = {"core": _ss._ss_loaded_stamp, "app": {}}  # stamp written by the previous guard version
_reload_changed_code()

from sleepsense.logging_setup import setup_logging  # noqa: E402
from ui import nav as ui_nav  # noqa: E402
from ui import theme  # noqa: E402
from views import about, assessment, demo, engineering, home, research  # noqa: E402

setup_logging()
st.set_page_config(page_title="SleepSense · Sleep research prototype", page_icon="🌙",
                   layout="wide", initial_sidebar_state="collapsed")
theme.apply_theme()

# (slug, page, label). The default page's url_path is "", so the registry and the CSS keys use these explicit slugs.
# The five main sections are in the top bar; Professor Demo Mode is secondary (sidebar and page footer).
PAGES = [
    ("home", st.Page(home.render, title="Home", icon=":material/bedtime:", url_path="home", default=True), "Home"),
    ("assessment", st.Page(assessment.render, title="Sleep Assessment", icon=":material/assignment:",
                           url_path="assessment"), "Sleep Assessment"),
    ("research", st.Page(research.render, title="Research", icon=":material/science:", url_path="research"), "Research"),
    ("engineering", st.Page(engineering.render, title="Engineering", icon=":material/speed:", url_path="engineering"),
     "Engineering"),
    ("about", st.Page(about.render, title="About Us", icon=":material/group:", url_path="about"), "About Us"),
]
DEMO = st.Page(demo.render, title="Professor Demo Mode", icon=":material/co_present:", url_path="demo")

ui_nav.PAGES.update({slug: page for slug, page, _ in PAGES}, demo=DEMO)

current = st.navigation([*(p for _, p, _ in PAGES), DEMO], position="hidden")
active = next((slug for slug, page in ui_nav.PAGES.items() if page is current or page.url_path == current.url_path), "home")

# Sticky navigation bar (st.page_link keeps the session, so results survive page changes).
with st.container(key="ss_topnav"):
    cols = st.columns(len(PAGES) + 1)
    with cols[0], st.container(key="ss_nav_brand"):
        st.page_link(ui_nav.PAGES["home"], label="SleepSense", icon=":material/bedtime:")
    for col, (slug, page, label) in zip(cols[1:], PAGES):
        with col, st.container(key=f"ss_nav_{slug}"):
            st.page_link(page, label=label)
st.markdown(f"<style>.st-key-ss_nav_{active} [data-testid='stPageLink'] a {{ background: linear-gradient(100deg,"
            f" #a78bfa, #67e8f9) !important; }} .st-key-ss_nav_{active} [data-testid='stPageLink'] "
            f"a p {{ color: #0a0e2c !important; font-weight: 700; }}</style>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown(f'<div style="display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .8rem 0">{theme.logo(40)}'
                '<div style="font-weight:750;font-size:1.2rem;color:#fff">SleepSense</div></div>',
                unsafe_allow_html=True)
    st.page_link(DEMO, label="Professor Demo Mode")
    st.toggle("Projector mode (larger text)", key="projector_mode")
    st.caption("Research prototype · not a medical device")

current.run()
theme.footer()
with st.container(key="ss_footer_demo"):
    st.page_link(DEMO, label="Professor Demo Mode", icon=":material/co_present:")
