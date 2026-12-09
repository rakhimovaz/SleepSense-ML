"""Visual identity: CSS, logo, Plotly template and small HTML helpers.

No remote fonts or CDNs are loaded, so the app works offline in the classroom.
"""
from __future__ import annotations

import html as _html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

VIOLET = "#a78bfa"
LAVENDER = "#c4b5fd"
CYAN = "#67e8f9"
PINK = "#f0abfc"
AMBER = "#fcd34d"
MUTED = "#9ca3c9"
TEXT = "#e8e6ff"
RED = "#fb7185"
GREEN = "#6ee7b7"
MODEL_COLORS = {"Baseline": "#6b7280", "Logistic Regression": VIOLET, "Random Forest": CYAN, "XGBoost": PINK}

LOGO_SVG = """
<svg viewBox="0 0 64 64" width="{size}" height="{size}" role="img" aria-label="SleepSense logo">
  <defs>
    <linearGradient id="ssg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#e9e4ff"/><stop offset="1" stop-color="#a78bfa"/>
    </linearGradient>
    <mask id="ssm"><rect width="64" height="64" fill="white"/><circle cx="40" cy="24" r="22" fill="black"/></mask>
  </defs>
  <circle cx="30" cy="34" r="24" fill="url(#ssg)" mask="url(#ssm)"/>
  <g stroke="#67e8f9" stroke-width="1.6" opacity="0.95">
    <line x1="36" y1="30" x2="46" y2="38"/><line x1="46" y1="38" x2="54" y2="28"/>
    <line x1="46" y1="38" x2="42" y2="50"/><line x1="36" y1="30" x2="54" y2="28"/>
  </g>
  <g fill="#67e8f9"><circle cx="36" cy="30" r="2.6"/><circle cx="46" cy="38" r="3"/>
    <circle cx="54" cy="28" r="2.4"/><circle cx="42" cy="50" r="2.2"/></g>
</svg>
"""

CSS = """
<style>
:root { --ss-violet:#a78bfa; --ss-lav:#c4b5fd; --ss-cyan:#67e8f9; --ss-muted:#9ca3c9;
        --ss-glass: rgba(30, 36, 84, 0.42); --ss-border: rgba(196,181,253,0.18); }
html, body, [class*="css"] { font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif; }
[data-testid="stAppViewContainer"] {
  background: radial-gradient(1200px 600px at 75% -10%, #2a1f6b 0%, rgba(42,31,107,0) 60%),
              radial-gradient(900px 500px at 0% 100%, #0e3b5c 0%, rgba(14,59,92,0) 55%),
              linear-gradient(180deg, #070b1f 0%, #0a1030 60%, #070b1f 100%);
}
[data-testid="stAppViewContainer"]::before {
  content:""; position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.55;
  background-image:
    radial-gradient(1px 1px at 10% 20%, #fff 50%, transparent 51%), radial-gradient(1px 1px at 30% 70%, #fff 50%, transparent 51%),
    radial-gradient(1.5px 1.5px at 55% 15%, #e9e4ff 50%, transparent 51%), radial-gradient(1px 1px at 80% 40%, #fff 50%, transparent 51%),
    radial-gradient(1px 1px at 90% 85%, #fff 50%, transparent 51%), radial-gradient(1.5px 1.5px at 20% 90%, #c4b5fd 50%, transparent 51%),
    radial-gradient(1px 1px at 65% 60%, #fff 50%, transparent 51%), radial-gradient(1px 1px at 45% 35%, #67e8f9 50%, transparent 51%),
    radial-gradient(1px 1px at 5% 55%, #fff 50%, transparent 51%), radial-gradient(1.2px 1.2px at 72% 8%, #fff 50%, transparent 51%);
  animation: ss-twinkle 7s ease-in-out infinite alternate;
}
@keyframes ss-twinkle { from { opacity:.35 } to { opacity:.7 } }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: rgba(9, 13, 38, 0.92); border-right: 1px solid var(--ss-border); }
.block-container { padding-top: 2.2rem; max-width: 1240px; position: relative; z-index: 1; }
h1, h2, h3 { letter-spacing: -0.01em; }
h1 { font-weight: 750; } h2 { font-weight: 700; }
p, li, label, .stMarkdown { font-size: 1.02rem; line-height: 1.6; }
[data-testid="stForm"], [data-testid="stExpander"] details {
  background: var(--ss-glass); border-color: var(--ss-border) !important; border-radius: 18px;
}
.ss-card { background: var(--ss-glass); border:1px solid var(--ss-border); border-radius:18px;
  padding: 1.1rem 1.3rem; backdrop-filter: blur(10px); height:100%; }
.ss-card h4 { margin: 0 0 .35rem 0; font-size: 1.05rem; color: var(--ss-lav); }
.ss-card p { margin: 0; color: #cfd0ee; font-size: .98rem; }
.ss-kpi { background: var(--ss-glass); border:1px solid var(--ss-border); border-radius:16px; padding: .9rem 1.1rem; }
.ss-kpi .v { font-size: 1.9rem; font-weight: 750; color: #fff; line-height:1.15; font-variant-numeric: tabular-nums; }
.ss-kpi .l { font-size: .85rem; color: var(--ss-muted); text-transform: uppercase; letter-spacing: .06em; }
.ss-kpi .s { font-size: .82rem; color: var(--ss-muted); }
.ss-eyebrow { color: var(--ss-cyan); font-weight: 650; letter-spacing: .14em; text-transform: uppercase; font-size: .8rem; }
.ss-hero h1 { font-size: 3.4rem; line-height: 1.05; margin: .3rem 0 .6rem 0;
  background: linear-gradient(90deg, #fff 0%, #c4b5fd 55%, #67e8f9 100%); -webkit-background-clip: text; color: transparent; }
.ss-hero .tag { font-size: 1.35rem; color: #d9d6ff; margin-bottom: .8rem; }
.ss-hero .lead { color: #c3c5e8; font-size: 1.08rem; max-width: 40rem; }
.ss-moon-wrap { display:flex; justify-content:center; align-items:center; min-height: 300px; }
.ss-moon { width: 220px; height: 220px; border-radius: 50%;
  box-shadow: inset -46px 22px 0 0 #eae6ff, 0 0 60px 6px rgba(167,139,250,.35), 0 0 140px 30px rgba(103,232,249,.12);
  transform: rotate(-18deg); animation: ss-float 9s ease-in-out infinite; }
@keyframes ss-float { 0%,100% { transform: rotate(-18deg) translateY(0) } 50% { transform: rotate(-18deg) translateY(-8px) } }
.ss-disclaimer { border-left: 3px solid var(--ss-cyan); background: rgba(103,232,249,.07); padding:.7rem 1rem;
  border-radius: 10px; color:#cfeff6; font-size:.95rem; }
.ss-pill { display:inline-block; padding:.18rem .65rem; border-radius:999px; font-size:.82rem; font-weight:600;
  border:1px solid var(--ss-border); background: rgba(167,139,250,.12); color: var(--ss-lav); margin-right:.35rem; }
.ss-result { border-radius: 20px; padding: 1.3rem 1.5rem; border:1px solid var(--ss-border);
  background: linear-gradient(135deg, rgba(167,139,250,.18), rgba(103,232,249,.08)); }
.ss-result .cls { font-size: 1.7rem; font-weight: 750; color: #fff; }
.ss-steps { display:flex; gap:.4rem; margin: .4rem 0 1rem 0; flex-wrap: wrap; }
.ss-step { flex:1; min-width: 110px; padding:.5rem .6rem; border-radius: 12px; font-size:.82rem; text-align:center;
  border:1px solid var(--ss-border); color: var(--ss-muted); background: rgba(255,255,255,.02); }
.ss-step.done { color: var(--ss-lav); border-color: rgba(167,139,250,.45); }
.ss-step.now { color: #0a0f2e; background: linear-gradient(90deg, #c4b5fd, #67e8f9); font-weight: 700; }
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 12px; font-weight: 650; border: 1px solid var(--ss-border); }
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {
  background: linear-gradient(90deg, #8b5cf6, #22d3ee); color: #070b1f; border: none; }
body.ss-projector p, body.ss-projector li, body.ss-projector label { font-size: 1.18rem !important; }
@media (prefers-reduced-motion: reduce) {
  [data-testid="stAppViewContainer"]::before, .ss-moon { animation: none !important; }
  * { transition: none !important; scroll-behavior: auto !important; }
}
@media (max-width: 760px) { .ss-hero h1 { font-size: 2.4rem; } .ss-moon { width: 150px; height: 150px; } }
</style>
"""

PROJECTOR_CSS = """
<style>
p, li, label, .stMarkdown, [data-testid="stMarkdownContainer"] p { font-size: 1.2rem !important; }
.ss-kpi .v { font-size: 2.3rem !important; } h1 { font-size: 2.9rem !important; } h2 { font-size: 2.1rem !important; }
.block-container { max-width: 1400px; }
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    if st.session_state.get("projector_mode"):
        st.markdown(PROJECTOR_CSS, unsafe_allow_html=True)
    _register_plotly_template()


def logo(size: int = 40) -> str:
    return " ".join(LOGO_SVG.format(size=size).split())


def html(markup: str) -> None:
    """Render raw HTML. Whitespace is collapsed so Markdown never turns indented lines into code blocks."""
    st.markdown(" ".join(markup.split()), unsafe_allow_html=True)


def esc(text: object) -> str:
    return _html.escape(str(text))


def card(title: str, body: str) -> None:
    st.markdown(f'<div class="ss-card"><h4>{esc(title)}</h4><p>{esc(body)}</p></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="s">{esc(sub)}</div>' if sub else ""
    st.markdown(f'<div class="ss-kpi"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div>{sub_html}</div>',
                unsafe_allow_html=True)


def disclaimer(text: str | None = None) -> None:
    text = text or ("Research prototype for a university study. SleepSense does not diagnose, treat or assess "
                    "clinical risk. Model scores are uncalibrated. Consult a qualified professional about sleep concerns.")
    st.markdown(f'<div class="ss-disclaimer">ⓘ {esc(text)}</div>', unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, lead: str = "") -> None:
    st.markdown(f'<div class="ss-eyebrow">{esc(eyebrow)}</div>', unsafe_allow_html=True)
    st.title(title)
    if lead:
        st.markdown(f'<p style="color:#c3c5e8;max-width:52rem">{esc(lead)}</p>', unsafe_allow_html=True)


def _register_plotly_template() -> None:
    if "sleepsense" in pio.templates:
        return
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, Inter, Segoe UI, sans-serif", color=TEXT, size=15),
        colorway=[VIOLET, CYAN, PINK, AMBER, LAVENDER, GREEN],
        xaxis=dict(gridcolor="rgba(196,181,253,0.10)", zerolinecolor="rgba(196,181,253,0.25)", linecolor="rgba(196,181,253,0.25)"),
        yaxis=dict(gridcolor="rgba(196,181,253,0.10)", zerolinecolor="rgba(196,181,253,0.25)", linecolor="rgba(196,181,253,0.25)"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.18, x=0),
        hoverlabel=dict(bgcolor="#151b45", bordercolor=VIOLET, font=dict(color=TEXT, size=14)),
        margin=dict(l=10, r=10, t=50, b=10), title=dict(font=dict(size=17, color=LAVENDER), x=0, xanchor="left"),
    )
    pio.templates["sleepsense"] = t
    pio.templates.default = "plotly_dark+sleepsense"


def chart(fig: go.Figure, height: int = 380) -> None:
    fig.update_layout(height=height, template="plotly_dark+sleepsense",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(255,255,255,0.02)")
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displaylogo": False, "displayModeBar": "hover"})
