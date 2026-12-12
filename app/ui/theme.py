"""Visual identity: CSS, logo, Plotly template and small HTML helpers.

Design: midnight-blue night sky with a CSS starfield, a glowing moon, violet and
cyan gradients, glass (backdrop-blur) surfaces and rounded cards. All motion is
CSS-only, slow and subtle, and is switched off for users who prefer reduced
motion. No remote fonts, scripts or CDNs are loaded, so the app also works
offline in the classroom (system font stack).
"""
from __future__ import annotations

import html as _html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

VIOLET = "#a78bfa"
DEEP_VIOLET = "#8b5cf6"
LAVENDER = "#c4b5fd"
CYAN = "#67e8f9"
DEEP_CYAN = "#22d3ee"
PINK = "#f0abfc"
AMBER = "#fcd34d"
MUTED = "#a3a8d6"
TEXT = "#eef0ff"
RED = "#fb7185"
GREEN = "#6ee7b7"
MODEL_COLORS = {"Baseline": "#6b7280", "Logistic Regression": VIOLET, "Random Forest": CYAN, "XGBoost": PINK}

LOGO_SVG = """
<svg viewBox="0 0 64 64" width="{size}" height="{size}" role="img" aria-label="SleepSense logo">
  <defs>
    <linearGradient id="ssg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#f1edff"/><stop offset="1" stop-color="#a78bfa"/>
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

# Star layers: many tiny radial gradients tiled over the page (cheap, no images, no JS).
_STARS_SMALL = ", ".join(
    f"radial-gradient(1px 1px at {x}px {y}px, rgba(255,255,255,{a}) 50%, transparent 51%)"
    for x, y, a in [(23, 41, .9), (87, 133, .7), (141, 19, .8), (199, 171, .6), (251, 77, .9), (37, 219, .7),
                    (113, 257, .8), (283, 211, .6), (171, 109, .5), (311, 29, .8), (61, 301, .6), (233, 293, .7)]
)
_STARS_BRIGHT = ", ".join(
    f"radial-gradient({r}px {r}px at {x}% {y}%, {c} 50%, transparent 52%)"
    for x, y, r, c in [(8, 12, 2, "#ffffff"), (22, 64, 1.6, "#e9e4ff"), (37, 28, 1.8, "#c4b5fd"), (51, 81, 1.6, "#ffffff"),
                       (63, 9, 2, "#e0f7ff"), (71, 47, 1.5, "#ffffff"), (84, 72, 1.9, "#c4b5fd"), (93, 21, 1.6, "#67e8f9"),
                       (14, 90, 1.7, "#ffffff"), (45, 52, 1.4, "#e9e4ff"), (78, 93, 1.6, "#ffffff"), (29, 6, 1.4, "#67e8f9")]
)

CSS = """
<style>
:root {
  --ss-bg0:#050816; --ss-bg1:#0a0f2e; --ss-bg2:#111843;
  --ss-violet:#a78bfa; --ss-deep-violet:#8b5cf6; --ss-lav:#c4b5fd; --ss-cyan:#67e8f9; --ss-deep-cyan:#22d3ee;
  --ss-text:#eef0ff; --ss-muted:#b0b5e0;
  --ss-glass: rgba(22, 28, 74, 0.46); --ss-glass-strong: rgba(18, 23, 62, 0.72);
  --ss-border: rgba(196,181,253,0.16); --ss-border-strong: rgba(196,181,253,0.34);
  --ss-radius: 22px; --ss-shadow: 0 18px 50px -20px rgba(5, 8, 30, .85);
  --ss-grad: linear-gradient(100deg, #a78bfa 0%, #8b5cf6 35%, #22d3ee 100%);
  --ss-display: "SF Pro Display", -apple-system, BlinkMacSystemFont, "Segoe UI Variable Display", "Segoe UI", Inter, Roboto, sans-serif;
}
html { scroll-behavior: smooth; } [data-testid="stMain"] { scroll-padding-top: 6rem; overflow-x: hidden; overflow-anchor: none; }
html, body, [class*="css"], .stMarkdown, button, input, textarea, select {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI Variable Text", "Segoe UI", Inter, Roboto, sans-serif;
}
/* ---------------------------------------------------------------- night sky */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 520px at 78% -6%, rgba(139,92,246,.34) 0%, rgba(139,92,246,0) 62%),
    radial-gradient(760px 460px at 8% 18%, rgba(76,29,149,.30) 0%, rgba(76,29,149,0) 60%),
    radial-gradient(900px 600px at 50% 112%, rgba(14,116,144,.30) 0%, rgba(14,116,144,0) 60%),
    linear-gradient(180deg, var(--ss-bg0) 0%, var(--ss-bg1) 46%, #070b24 100%);
  background-attachment: fixed;
}
[data-testid="stAppViewContainer"]::before, [data-testid="stAppViewContainer"]::after {
  content:""; position:fixed; inset:-10%; pointer-events:none; z-index:0;
}
[data-testid="stAppViewContainer"]::before {
  background-image: STARS_SMALL; background-size: 331px 331px; opacity:.55;
  animation: ss-twinkle 9s ease-in-out infinite alternate;
}
[data-testid="stAppViewContainer"]::after {
  background-image: STARS_BRIGHT; opacity:.8;
  animation: ss-drift 140s linear infinite, ss-twinkle 6s ease-in-out infinite alternate-reverse;
}
@keyframes ss-twinkle { from { opacity:.35 } to { opacity:.85 } }
@keyframes ss-drift { from { transform: translateY(0) } to { transform: translateY(-4%) } }
[data-testid="stHeader"] { background: transparent; pointer-events: none; }
/* The empty header strip must not swallow clicks meant for the floating navigation; its own controls stay clickable. */
[data-testid="stHeader"] button, [data-testid="stHeader"] a, [data-testid="stHeader"] [role="button"] { pointer-events: auto; }
/* Streamlit's "running" indicator would sit on top of the navigation bar: show it in the bottom corner instead. */
[data-testid="stStatusWidget"] { position: fixed; top: auto; bottom: 1rem; right: 1rem; }
[data-testid="stMain"], .block-container { position: relative; z-index: 1; }
.block-container { padding-top: 0; padding-bottom: 4rem; max-width: 1220px; }
[data-testid="stSidebar"] { background: rgba(8, 11, 34, 0.94); border-right: 1px solid var(--ss-border); }
::selection { background: rgba(167,139,250,.35); }

/* ---------------------------------------------------------------- typography */
h1, h2, h3, h4, h5 { font-family: var(--ss-display); letter-spacing: -0.022em; color: var(--ss-text); }
h1 { font-weight: 760; } h2 { font-weight: 720; } h3, h4, h5 { font-weight: 680; }
p, li, label, .stMarkdown { font-size: 1.01rem; line-height: 1.65; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li { color: #d6d8f5; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--ss-muted) !important; opacity: 1 !important; }
[data-testid="stCaptionContainer"] p { color: #b9bde6 !important; opacity: 1 !important; }
a { color: var(--ss-cyan); }
.ss-gradient-text { background: linear-gradient(92deg, #ffffff 0%, #ddd6fe 38%, #a78bfa 64%, #67e8f9 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.ss-eyebrow { display:inline-flex; align-items:center; gap:.45rem; color: var(--ss-lav); font-weight: 650;
  letter-spacing: .16em; text-transform: uppercase; font-size: .74rem; padding:.32rem .8rem; border-radius:999px;
  border:1px solid var(--ss-border); background: rgba(167,139,250,.08); }
.ss-eyebrow::before { content:""; width:6px; height:6px; border-radius:50%; background: var(--ss-cyan);
  box-shadow: 0 0 10px var(--ss-cyan); }
.ss-hero [data-testid="stHeaderActionElements"], .ss-page-head [data-testid="stHeaderActionElements"],
.ss-card [data-testid="stHeaderActionElements"], .ss-form-title [data-testid="stHeaderActionElements"] { display: none; }
.ss-page-head { margin: .8rem 0 1.2rem 0; }
.ss-page-head h1 { font-size: clamp(1.9rem, 4vw, 2.7rem); line-height: 1.14; margin: .8rem 0 .5rem 0; padding: 0; }
.ss-page-head p { color: #c3c6ea; max-width: 54rem; font-size: 1.07rem; margin: 0; }
.ss-section-title { font-family: var(--ss-display); font-size: clamp(1.5rem, 3vw, 2.1rem); font-weight: 720;
  letter-spacing: -0.02em; margin: 2.6rem 0 .35rem 0; color: var(--ss-text); }
.ss-section-lead { color: var(--ss-muted); margin: 0 0 1.2rem 0; max-width: 46rem; }

/* ---------------------------------------------------------------- sticky navigation */
/* The wrapper is sticky and carries an opaque strip, so page headings disappear behind it instead of showing through. */
:has(> .st-key-ss_topnav) { position: sticky; top: 0; z-index: 1000; padding: .7rem 0 .5rem 0; }
:has(> .st-key-ss_topnav)::before { content:""; position: absolute; top: -2rem; bottom: -.9rem; left: 50%; width: 100vw;
  transform: translateX(-50%); z-index: -1; pointer-events: none;
  background: linear-gradient(180deg, #080c24 0%, #080c24 82%, rgba(8,12,36,0) 100%); }
.st-key-ss_topnav { margin: 0 auto; width: 100%; max-width: 1120px; padding: .25rem .5rem; border-radius: 999px;
  background: #10163d; border: 1px solid var(--ss-border-strong); }
.st-key-ss_topnav [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: .2rem !important;
  align-items: center; padding: 3px 2px; }
.st-key-ss_topnav [data-testid="stColumn"] > div, .st-key-ss_topnav [class*="st-key-ss_nav_"],
.st-key-ss_topnav [data-testid="stPageLink"], .st-key-ss_topnav [data-testid="stPageLink"] > div { overflow: visible !important; }
.st-key-ss_topnav [data-testid="stColumn"] { min-width: max-content !important; width: auto !important; flex: 0 0 auto !important; }
.st-key-ss_topnav [data-testid="stColumn"]:first-child { margin-right: auto; }
.st-key-ss_topnav [data-testid="stPageLink"] a { border-radius: 999px; padding: .42rem 1rem; margin: 0; cursor: pointer;
  touch-action: manipulation; -webkit-tap-highlight-color: transparent;
  transition: background .2s ease; white-space: nowrap; }
.st-key-ss_topnav [data-testid="stPageLink"] a p { font-size: .95rem; color: #dcdef8; font-weight: 580; }
.st-key-ss_topnav [data-testid="stPageLink"] a:hover { background: rgba(167,139,250,.18); }
.st-key-ss_topnav [data-testid="stPageLink"] a:hover p { color: #fff; }
.st-key-ss_nav_brand [data-testid="stPageLink"] a { background: transparent !important; }
.st-key-ss_nav_brand [data-testid="stPageLink"] a p { font-family: var(--ss-display); font-weight: 760 !important;
  font-size: 1.06rem !important; color: #fff !important; letter-spacing: -.01em; }
.st-key-ss_nav_brand [data-testid="stPageLink"] a span[data-testid="stIconMaterial"] { color: var(--ss-lav); }
a:focus-visible, button:focus-visible, summary:focus-visible { outline: 3px solid var(--ss-cyan) !important; outline-offset: 2px; }

/* ---------------------------------------------------------------- section switcher inside a page */
[class*="st-key-ss_sections_"] { margin: .2rem 0 1rem 0; }
[class*="st-key-ss_sections_"] [data-testid="stButtonGroup"] > div { flex-wrap: wrap; gap: .4rem; }
[class*="st-key-ss_sections_"] button { border-radius: 999px !important; border: 1px solid var(--ss-border) !important;
  background: rgba(255,255,255,.04); padding: .45rem 1rem; min-height: 2.5rem; margin: 0 !important; }
[class*="st-key-ss_sections_"] button p { font-size: .93rem; font-weight: 600; color: #d6d8f5; }
[class*="st-key-ss_sections_"] button:hover { border-color: var(--ss-violet) !important; }
[class*="st-key-ss_sections_"] button[kind="segmented_controlActive"] { background: rgba(167,139,250,.26) !important;
  border-color: var(--ss-violet) !important; }
[class*="st-key-ss_sections_"] button[kind="segmented_controlActive"] p { color: #fff; }

/* ---------------------------------------------------------------- glass surfaces */
.ss-card, .ss-kpi, .ss-stat { background: var(--ss-glass); border: 1px solid var(--ss-border); border-radius: var(--ss-radius);
  backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px); box-shadow: var(--ss-shadow); }
.ss-card { padding: 1.25rem 1.35rem; height: 100%; min-height: 10.5rem; }
.ss-card.ss-viz { padding: 1.2rem 1.6rem; min-height: 0; max-width: 860px; margin: 0 auto; }
.ss-env .ss-card, .ss-card.compact { min-height: 0; }
.ss-card h4 { margin: 0 0 .4rem 0; padding: 0; font-size: 1.12rem; color: var(--ss-lav); }
.ss-card p { margin: 0; color: #d6d8f5; font-size: 1rem; line-height: 1.6; }
.ss-card:has(.ss-role) { min-height: 14.5rem; }
.ss-card p.ss-role { color: var(--ss-cyan); font-size: .92rem; margin-bottom: .5rem; }
.ss-card .ss-step-n { display:inline-flex; width: 30px; height: 30px; border-radius: 10px; align-items:center;
  justify-content:center; font-weight: 700; font-size: .88rem; color: #0b1030; background: var(--ss-grad); margin-bottom:.7rem; }
.ss-kpi { padding: 1rem 1.15rem; margin-bottom: .4rem; }
.ss-kpi .v { font-family: var(--ss-display); white-space: nowrap; font-size: clamp(1.25rem, 2vw, 1.7rem); font-weight: 740; color: #fff; line-height: 1.15;
  font-variant-numeric: tabular-nums; letter-spacing: -.02em; }
.ss-kpi .l { font-size: .88rem; color: #c3c6ea; font-weight: 600; margin-bottom: .2rem; }
.ss-kpi .s { font-size: .85rem; color: var(--ss-muted); margin-top: .15rem; }
[data-testid="stForm"], [data-testid="stExpander"] details {
  background: var(--ss-glass); border: 1px solid var(--ss-border) !important; border-radius: var(--ss-radius);
  backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); }
[data-testid="stForm"] { padding: 1.4rem 1.5rem; }
[data-testid="stExpander"] summary:hover { color: var(--ss-lav); }
[data-testid="stPlotlyChart"] { background: rgba(16, 21, 60, .42); border: 1px solid var(--ss-border); border-radius: var(--ss-radius);
  padding: .55rem .7rem .3rem .7rem; box-shadow: var(--ss-shadow); }
[data-testid="stDataFrame"] { border: 1px solid var(--ss-border); border-radius: 16px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 16px; }
[data-testid="stImage"] img { border-radius: 14px; }
[class*="st-key-ss_fig_"] { background: #ffffff; border-radius: var(--ss-radius); padding: .9rem; box-shadow: var(--ss-shadow); }
hr { border-color: var(--ss-border) !important; }

/* ---------------------------------------------------------------- tabs: second level, underlined */
[data-baseweb="tab-list"] { gap: .2rem; border-bottom: 1px solid var(--ss-border); max-width: 100%; overflow-x: auto; scrollbar-width: none; }
[data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
[data-baseweb="tab"] { padding: .5rem .9rem !important; height: auto !important; background: transparent; white-space: nowrap; }
[data-baseweb="tab"] p { font-size: .96rem !important; font-weight: 600; color: #c4c7ea; }
[data-baseweb="tab"]:hover p, [data-baseweb="tab"][aria-selected="true"] p { color: #fff !important; }
[data-baseweb="tab-highlight"] { background: var(--ss-cyan) !important; height: 3px !important; border-radius: 3px; }
[data-baseweb="tab-border"] { display: none; }
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1.2rem; }

/* ---------------------------------------------------------------- inputs and buttons */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"] {
  border-radius: 12px !important; background: rgba(255,255,255,.07) !important;
  border: 1px solid rgba(196,181,253,.42) !important; }
[data-baseweb="input"] > div, [data-baseweb="base-input"], [data-testid="stNumberInputContainer"] { background: transparent !important; border-color: transparent !important; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within { border-color: var(--ss-violet) !important;
  box-shadow: 0 0 0 3px rgba(167,139,250,.18); }
.stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 999px; font-weight: 650; border: 1px solid var(--ss-border-strong); background: rgba(255,255,255,.04);
  padding: .55rem 1.3rem; min-height: 2.9rem; transition: box-shadow .2s ease, background .2s ease, filter .2s ease;
  cursor: pointer; touch-action: manipulation; -webkit-tap-highlight-color: transparent; }
.stButton button:hover, .stDownloadButton button:hover { background: rgba(167,139,250,.12);
  border-color: var(--ss-violet); }
.stButton button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"], .stDownloadButton button[kind="primary"] {
  background: var(--ss-grad); color: #070b1f; border: none; box-shadow: 0 10px 30px -10px rgba(139,92,246,.75); }
.stButton button[kind="primary"]:hover, [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
  box-shadow: 0 14px 38px -10px rgba(34,211,238,.6); filter: brightness(1.06); }
.stButton button:disabled { opacity: .45; cursor: not-allowed; box-shadow: none !important; }
.stButton button:active, .stDownloadButton button:active, [data-testid="stFormSubmitButton"] > button:active {
  filter: brightness(.94); }
.stButton button[kind="primary"] p, [data-testid="stFormSubmitButton"] > button[kind="primary"] p { color: #070b1f; font-weight: 700; }
[data-testid="stProgress"] > div > div > div > div { background: var(--ss-grad); }

/* ---------------------------------------------------------------- call-to-action links (instant page switch) */
.st-key-ss_cta_primary [data-testid="stPageLink"] a, .st-key-ss_cta_secondary [data-testid="stPageLink"] a {
  display: flex; justify-content: center; align-items: center; gap: .45rem; width: 100%; min-height: 3.1rem;
  border-radius: 999px; padding: .6rem 1.3rem; cursor: pointer; touch-action: manipulation;
  -webkit-tap-highlight-color: transparent; transition: box-shadow .2s ease, background .2s ease, filter .2s ease; }
.st-key-ss_cta_primary [data-testid="stPageLink"] a { background: var(--ss-grad); box-shadow: 0 10px 30px -10px rgba(139,92,246,.75); }
.st-key-ss_cta_primary [data-testid="stPageLink"] a:hover { box-shadow: 0 14px 38px -10px rgba(34,211,238,.6); filter: brightness(1.06); }
.st-key-ss_cta_primary [data-testid="stPageLink"] a p, .st-key-ss_cta_primary [data-testid="stPageLink"] a span { color: #070b1f !important; font-weight: 700; }
.st-key-ss_cta_secondary [data-testid="stPageLink"] a { border: 1px solid var(--ss-border-strong); background: rgba(255,255,255,.04); }
.st-key-ss_cta_secondary [data-testid="stPageLink"] a:hover { background: rgba(167,139,250,.14); border-color: var(--ss-violet); }
.st-key-ss_cta_secondary [data-testid="stPageLink"] a p { color: #fff !important; font-weight: 650; }
.st-key-ss_cta_primary [data-testid="stPageLink"] a:active, .st-key-ss_cta_secondary [data-testid="stPageLink"] a:active { filter: brightness(.94); }

/* ---------------------------------------------------------------- hero */
.st-key-ss_hero { position: relative; min-height: min(74vh, 720px); display: flex; flex-direction: column;
  justify-content: center; padding: 3rem 0 2rem 0; }
.ss-hero { position: static; text-align: center; max-width: 900px; margin: 0 auto; }
.ss-hero h1 { font-size: clamp(2.3rem, 6vw, 4.4rem); line-height: 1.02; font-weight: 780; letter-spacing: -0.04em;
  margin: 1.3rem 0 1.2rem 0; padding: 0; }
.ss-hero h1 .l2 { display:block; background: linear-gradient(92deg, #c4b5fd 0%, #a78bfa 35%, #67e8f9 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.ss-hero h1 .l1 { display:block; color: #fbfaff; }
.ss-hero .lead { color: #c6c9ec; font-size: clamp(1.02rem, 1.6vw, 1.2rem); max-width: 44rem; margin: 0 auto 1.6rem auto; line-height: 1.65; }
.st-key-ss_hero_actions [data-testid="stHorizontalBlock"] { justify-content: center; }
.st-key-ss_hero_actions [data-testid="stColumn"] { flex: 0 1 280px !important; min-width: 240px !important; }
.st-key-ss_hero_actions .stButton button { padding: .8rem 1.4rem; font-size: 1rem; }
.ss-hero h1, .ss-hero p, .ss-hero .ss-eyebrow { position: relative; z-index: 1; }
.ss-moon { position: absolute; top: 2.2rem; right: 1%; width: 150px; height: 150px; border-radius: 50%; pointer-events: none; z-index: 0;
  background: radial-gradient(circle at 34% 30%, #ffffff 0%, #f1eeff 22%, #d9d4fb 48%, #aaa2e3 78%, #8d84cc 100%);
  box-shadow: 0 0 40px 6px rgba(221,214,254,.42), 0 0 110px 30px rgba(139,92,246,.28), 0 0 220px 70px rgba(34,211,238,.10);
  animation: ss-float 11s ease-in-out infinite; }
.ss-moon::before, .ss-moon::after { content:""; position:absolute; border-radius:50%; background: rgba(141,132,204,.35); }
.ss-moon::before { width: 26px; height: 26px; top: 48px; left: 82px; box-shadow: -38px 40px 0 -6px rgba(141,132,204,.28), 6px 58px 0 -10px rgba(141,132,204,.3); }
.ss-moon::after { width: 14px; height: 14px; top: 30px; left: 44px; }
@keyframes ss-float { 0%,100% { transform: translateY(0) } 50% { transform: translateY(-10px) } }
.ss-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .9rem; margin: .6rem 0 1rem 0; }
.ss-stat { padding: 1.1rem 1.15rem; text-align: center; }
.ss-stat .v { font-family: var(--ss-display); font-size: clamp(1.6rem, 3vw, 2.1rem); font-weight: 760; letter-spacing: -.02em;
  background: linear-gradient(92deg, #ffffff, #c4b5fd 60%, #67e8f9); -webkit-background-clip: text; background-clip: text; color: transparent; }
.ss-stat .l { color: #dfe0fa; font-size: .9rem; font-weight: 600; margin-top: .15rem; }
.ss-stat .s { color: #b4b8e0; font-size: .85rem; margin-top: .25rem; }
.ss-hero-note { text-align: center; color: #c3c6ea !important; font-size: .95rem !important; max-width: 42rem; margin: 1.2rem auto 0 auto !important; }

/* ---------------------------------------------------------------- model constellation */
.ss-constellation { width: 100%; height: auto; display:block; }
.ss-constellation .edge { fill: none; stroke: url(#ssEdge); stroke-linecap: round; }
.ss-constellation .node { fill: #c4b5fd; }
.ss-constellation .halo { fill: rgba(167,139,250,.18); }
.ss-constellation .out-core { fill: url(#ssOut); }
.ss-constellation .out-ring { fill: none; stroke: rgba(103,232,249,.55); stroke-width: 1.2; transform-box: fill-box;
  transform-origin: center; animation: ss-pulse 4.5s ease-out infinite; }
.ss-constellation text { fill: #cfd1ef; font-size: 12.5px; font-family: -apple-system, "Segoe UI", sans-serif; }
.ss-constellation text.v { fill: #8f93c4; font-size: 10.5px; }
@keyframes ss-pulse { 0% { transform: scale(1); opacity:.9 } 100% { transform: scale(1.9); opacity: 0 } }

/* ---------------------------------------------------------------- misc components */
.ss-disclaimer { border: 1px solid rgba(103,232,249,.25); background: rgba(34,211,238,.06); padding: .85rem 1.1rem;
  border-radius: 16px; color: #d2f3fa; font-size: .94rem; line-height: 1.55; }
.ss-note { border: 1px solid var(--ss-border); background: rgba(167,139,250,.07); padding: .85rem 1.1rem;
  border-radius: 16px; color: #dcdcf7; font-size: .94rem; line-height: 1.55; }
.ss-pill { display:inline-block; padding:.22rem .72rem; border-radius:999px; font-size:.8rem; font-weight:620;
  border:1px solid var(--ss-border); background: rgba(167,139,250,.12); color: var(--ss-lav); margin: 0 .35rem .35rem 0; }
.ss-pill.cyan { background: rgba(34,211,238,.1); color: var(--ss-cyan); border-color: rgba(103,232,249,.3); }
.ss-pill.warn { background: rgba(252,211,77,.1); color: #fde68a; border-color: rgba(252,211,77,.3); }
.ss-result { border-radius: var(--ss-radius); padding: 1.4rem 1.6rem; border:1px solid var(--ss-border-strong);
  background: linear-gradient(135deg, rgba(167,139,250,.20), rgba(34,211,238,.08)); box-shadow: var(--ss-shadow); }
.ss-result .cls { font-family: var(--ss-display); font-size: 1.75rem; font-weight: 760; color: #fff; letter-spacing: -.02em; }
.ss-result .cls { margin: .7rem 0 .3rem 0; } .ss-result p { margin: 0; max-width: 46rem; color: #e4e4fb; }
.ss-progress { display: flex; list-style: none; gap: .6rem; margin: 0 0 1.2rem 0 !important; padding: 0 !important; }
.ss-progress li { flex: 1; display: flex; align-items: center; gap: .55rem; margin: 0 !important; padding: .1rem 0 .6rem 0 !important;
  border-bottom: 4px solid rgba(196,181,253,.22); color: #b0b5e0 !important; font-size: .97rem !important; font-weight: 600; line-height: 1.25; }
.ss-progress li span { flex: 0 0 1.8rem; width: 1.8rem; height: 1.8rem; border-radius: 50%; display: inline-flex; align-items: center;
  justify-content: center; font-size: .88rem; font-weight: 700; border: 1px solid var(--ss-border-strong); }
.ss-progress li.done { border-color: var(--ss-violet); color: #dcd6ff !important; }
.ss-progress li.done span { background: rgba(167,139,250,.3); color: #fff; }
.ss-progress li.now { border-color: var(--ss-cyan); color: #fff !important; }
.ss-progress li.now span { background: var(--ss-grad); color: #070b1f; border: none; }
.st-key-ss_form { background: var(--ss-glass); border-radius: var(--ss-radius); border: 1px solid var(--ss-border-strong); padding: 1.5rem 1.6rem; }
.st-key-ss_form [data-testid="stColumn"] [data-testid="stVerticalBlock"] { gap: .55rem; }
.st-key-ss_form [data-testid="stWidgetLabel"] p { font-size: 1.03rem; font-weight: 620; color: #fff; }
.st-key-ss_form [data-testid="stRadio"] label p { font-size: 1rem; color: #e4e4fb; }
.st-key-ss_form [data-testid="stRadio"] [role="radiogroup"] { gap: .4rem 1.2rem; }
.st-key-ss_form [data-testid="stCaptionContainer"] p { color: #b9bde6; font-size: .92rem; margin-bottom: .7rem; }
.ss-form-title { font-size: 1.45rem !important; margin: 0 !important; padding: 0 !important; }
.ss-form-lead { margin: .3rem 0 .6rem 0 !important; color: #c3c6ea !important; }
.ss-field-error { color: #fda4af !important; font-size: .95rem !important; font-weight: 600; margin: 0 0 .7rem 0 !important; }
.ss-factors h4 span { color: #b9bde6; font-weight: 500; font-size: .9rem; }
.ss-factors ul { list-style: none; margin: .8rem 0 0 0 !important; padding: 0 !important; }
.ss-factors li { margin: 0 0 .9rem 0 !important; padding: 0 !important; }
.ss-factors .f { display: flex; justify-content: space-between; gap: 1rem; font-size: 1rem; }
.ss-factors .f b { color: #fff; text-align: right; }
.ss-factors .b { height: 7px; border-radius: 7px; background: rgba(255,255,255,.07); margin-top: .35rem; }
.ss-factors .b i { display: block; height: 100%; border-radius: 7px; }
/* architecture: two lanes that meet in one shared core; stacked on phones */
.ss-arch { display: grid; grid-template-columns: 2fr 1.1fr; gap: 1.1rem 0; align-items: center; }
.ss-arch .lane { grid-column: 1; display: grid; grid-template-columns: 1fr 56px 1fr 56px; align-items: center; }
.ss-arch .core { grid-column: 2; grid-row: 1 / span 2; align-self: stretch; display: flex; flex-direction: column; justify-content: center; }
.ss-arch .core .ss-node { margin-top: .8rem; }
.ss-node { background: #141b4a; border: 1px solid var(--ss-border-strong); border-radius: 16px; padding: .9rem 1rem; text-align: center; }
.ss-node b { display: block; color: #fff; font-size: 1.05rem; } .ss-node span { color: #c3c6ea; font-size: .92rem; line-height: 1.4; display: block; }
.ss-node.hi { background: linear-gradient(135deg, rgba(167,139,250,.36), rgba(34,211,238,.18)); border-color: var(--ss-violet); }
.ss-arrow { position: relative; height: 2px; background: var(--ss-cyan); margin: 0 10px; min-width: 20px; }
.ss-arrow::after { content:""; position: absolute; right: -1px; top: -5px; border: 6px solid transparent; border-left: 9px solid var(--ss-cyan); border-right: 0; }
.ss-arrow.down { width: 2px; min-width: 0; height: 26px; margin: 4px auto 12px auto; }
.ss-arrow.down::after { right: auto; left: -5px; top: auto; bottom: -8px; border: 6px solid transparent; border-top: 9px solid var(--ss-cyan); border-bottom: 0; }
.ss-flow { display: flex; align-items: center; } .ss-flow .ss-node { flex: 1; } .ss-flow .ss-arrow { flex: 0 0 22px; margin: 0 7px; }
.ss-steps { display:flex; gap:.45rem; margin: .5rem 0 1rem 0; flex-wrap: wrap; }
.ss-step { flex:1; min-width: 110px; padding:.55rem .6rem; border-radius: 14px; font-size:.82rem; text-align:center;
  border:1px solid var(--ss-border); color: var(--ss-muted); background: rgba(255,255,255,.02); }
.ss-step.done { color: var(--ss-lav); border-color: rgba(167,139,250,.45); }
.ss-step.now { color: #0a0f2e; background: var(--ss-grad); font-weight: 700; border-color: transparent; }
.ss-env { display:grid; grid-template-columns: 1fr 1fr; gap: .9rem; margin: .4rem 0 1.4rem 0; }
.ss-env .ss-card h4 { display:flex; align-items:center; gap:.5rem; }
.ss-footer { margin-top: 3.2rem; padding-top: 1.2rem; border-top: 1px solid var(--ss-border); color: var(--ss-muted);
  font-size: .85rem; display:flex; justify-content: space-between; flex-wrap: wrap; gap: .6rem; }
.st-key-ss_footer_demo { align-items: center; } .st-key-ss_footer_demo a p { color: #c3c6ea; font-size: .9rem; }
body.ss-projector p, body.ss-projector li, body.ss-projector label { font-size: 1.18rem !important; }

/* ---------------------------------------------------------------- responsive + reduced motion */
@media (max-width: 1280px) {
  .ss-moon { width: 104px; height: 104px; top: -.6rem; right: .5%; }
  .ss-moon::before { width: 18px; height: 18px; top: 34px; left: 58px; box-shadow: -26px 28px 0 -4px rgba(141,132,204,.28); }
  .ss-moon::after { width: 10px; height: 10px; top: 20px; left: 30px; }
}
@media (max-width: 900px) {
  .ss-arch { display: block; } .ss-arch .lane { grid-template-columns: 1fr 44px 1fr; margin-bottom: .8rem; }
  .ss-arch .lane .ss-arrow:last-child { display: none; } .ss-arch .core { position: relative; margin-top: 2.4rem; }
  .ss-arch .core::before { content:"↓"; position: absolute; top: -2.3rem; left: 0; right: 0; color: var(--ss-cyan); font-size: 1.5rem; line-height: 1.4; }
  .ss-node { padding: .8rem .5rem; } .ss-flow { flex-direction: column; align-items: stretch; }
  .ss-flow .ss-arrow { width: 2px; min-width: 0; height: 26px; flex: none; margin: 4px auto 12px auto; }
  .ss-flow .ss-arrow::after { right: auto; left: -5px; top: auto; bottom: -8px;
    border: 6px solid transparent; border-top: 9px solid var(--ss-cyan); border-bottom: 0; }
  .ss-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .ss-env { grid-template-columns: 1fr; }
  .ss-moon { width: 92px; height: 92px; top: .6rem; right: 0; }
  .ss-moon::before { width: 16px; height: 16px; top: 30px; left: 52px; }
}
@media (min-width: 761px) and (max-width: 1260px) {  /* keep the sidebar arrow clear of the brand */
  .st-key-ss_topnav .st-key-ss_nav_brand [data-testid="stPageLink"] a { padding-left: 2.2rem; }
}
@media (max-width: 760px) {
  /* phones: brand on the first row, the five sections always visible on the second */
  .st-key-ss_topnav { border-radius: 20px; padding: .2rem .3rem .3rem .3rem; }
  .st-key-ss_topnav [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; justify-content: space-between; gap: .5rem 0 !important; }
  .st-key-ss_topnav [data-testid="stColumn"]:first-child { flex: 1 0 100% !important; }
  .st-key-ss_topnav [data-testid="stPageLink"] a { padding: .45rem .4rem; }
  .st-key-ss_topnav .st-key-ss_nav_brand [data-testid="stPageLink"] a { padding: .3rem .5rem .3rem 2.4rem; }
  .st-key-ss_topnav [data-testid="stColumn"]:has(.st-key-ss_nav_home) { display: none; }  /* the brand link is Home */
  .st-key-ss_topnav [data-testid="stPageLink"] a p { font-size: .78rem; }
}
@media (max-width: 520px) {
  .st-key-ss_hero { min-height: auto; padding-top: 3.6rem; }
  .ss-stats { grid-template-columns: 1fr 1fr; gap: .6rem; }
  .ss-stat { padding: .85rem .7rem; }
  .ss-moon { width: 54px; height: 54px; top: 2.6rem; right: .3rem; opacity: .9; } .st-key-ss_hero .ss-moon { top: -3.4rem; }
  .ss-moon::before, .ss-moon::after { display: none; }
  .ss-progress { gap: .3rem; } .ss-progress li { flex-direction: column; text-align: center; font-size: .78rem !important; }
  .st-key-ss_form { padding: 1.1rem 1rem; } .ss-card, .ss-card:has(.ss-role) { min-height: 0; } [data-testid="stColumn"] .ss-card { margin-bottom: .6rem; }
  /* wide formulas and tables scroll inside their own box instead of being cut off */
  .katex-display, [data-testid="stMarkdownContainer"]:has(> table) { overflow-x: auto; overflow-y: hidden; }
}
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style>
""".replace("STARS_SMALL", _STARS_SMALL).replace("STARS_BRIGHT", _STARS_BRIGHT)

PROJECTOR_CSS = """
<style>
p, li, label, .stMarkdown, [data-testid="stMarkdownContainer"] p { font-size: 1.2rem !important; }
.ss-kpi .v { font-size: 2.3rem !important; } h1 { font-size: 2.9rem !important; } h2 { font-size: 2.1rem !important; }
.block-container { max-width: 1400px; }
</style>
"""

DEFAULT_DISCLAIMER = ("Research prototype for a university study. SleepSense does not diagnose, treat or assess "
                      "clinical risk. Model scores are uncalibrated. Consult a qualified professional about sleep concerns.")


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


def card(title: str, body: str, step: int | None = None) -> None:
    badge = f'<div class="ss-step-n">{step}</div>' if step is not None else ""
    st.markdown(f'<div class="ss-card">{badge}<h4>{esc(title)}</h4><p>{esc(body)}</p></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="s">{esc(sub)}</div>' if sub else ""
    st.markdown(f'<div class="ss-kpi"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div>{sub_html}</div>',
                unsafe_allow_html=True)


def disclaimer(text: str | None = None) -> None:
    st.markdown(f'<div class="ss-disclaimer">ⓘ {esc(text or DEFAULT_DISCLAIMER)}</div>', unsafe_allow_html=True)


def note(markup: str) -> None:
    """A soft violet information panel. `markup` may contain trusted inline HTML."""
    html(f'<div class="ss-note">{markup}</div>')


def page_header(eyebrow: str, title: str, lead: str = "") -> None:
    lead_html = f"<p>{esc(lead)}</p>" if lead else ""
    html(f'<div class="ss-page-head"><span class="ss-eyebrow">{esc(eyebrow)}</span>'
         f'<h1 class="ss-gradient-text">{esc(title)}</h1>{lead_html}</div>')


def section(title: str, lead: str = "") -> None:
    lead_html = f'<p class="ss-section-lead">{esc(lead)}</p>' if lead else ""
    html(f'<div class="ss-section-title" role="heading" aria-level="2">{esc(title)}</div>{lead_html}')


def footer() -> None:
    html('<div class="ss-footer"><span>SleepSense · research prototype · Central Asian University</span>'
         '<span>Not a medical device. Associations, not causes.</span></div>')


def _register_plotly_template() -> None:
    if "sleepsense" in pio.templates:
        return
    grid = "rgba(196,181,253,0.08)"
    axis = dict(gridcolor=grid, zerolinecolor="rgba(196,181,253,0.22)", linecolor="rgba(196,181,253,0.20)",
                tickfont=dict(color="#b9bce3", size=13), title=dict(font=dict(color="#b9bce3", size=13)))
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="-apple-system, 'SF Pro Text', 'Segoe UI', Inter, sans-serif", color=TEXT, size=14),
        colorway=[VIOLET, CYAN, PINK, AMBER, LAVENDER, GREEN],
        xaxis=axis, yaxis=axis,
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.18, x=0, font=dict(color="#c9cbed")),
        hoverlabel=dict(bgcolor="rgba(17,22,62,.96)", bordercolor=VIOLET, font=dict(color=TEXT, size=13)),
        margin=dict(l=10, r=10, t=56, b=10),
        title=dict(font=dict(size=16, color="#e4e1ff", family="-apple-system, 'SF Pro Display', 'Segoe UI', sans-serif"),
                   x=0.01, xanchor="left"),
        bargap=0.28,
    )
    pio.templates["sleepsense"] = t
    pio.templates.default = "plotly_dark+sleepsense"


def chart(fig: go.Figure, height: int = 380) -> None:
    fig.update_layout(height=height, template="plotly_dark+sleepsense",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displaylogo": False, "displayModeBar": "hover"})
