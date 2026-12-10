"""Data-driven decorative visuals and the research-figure frame.

The "model constellation" is the deployed model drawn honestly: 13 input
variables connected to ONE logistic-regression output (no hidden layers, because
the model has none). Line width and brightness are the exported grouped SHAP
importance of each variable, so the picture is a real chart, not decoration.
"""
from __future__ import annotations

import math

import streamlit as st

from sleepsense import research_data as rd
from sleepsense.schema import FEATURE_BY_NAME
from ui import theme


def constellation_svg() -> str:
    g = rd.shap_grouped()
    imp = dict(zip(g["original"], g["Importance"]))
    names = list(g["original"])  # already sorted by importance, largest first
    top = max(imp.values())
    w, h = 660, 440
    ox, oy = 548, h / 2
    n = len(names)
    parts = [
        f'<svg class="ss-constellation" viewBox="0 0 {w} {h}" role="img" '
        f'aria-label="The 13 input variables connected to one logistic-regression output; line width shows grouped SHAP importance.">',
        '<defs><linearGradient id="ssEdge" gradientUnits="userSpaceOnUse" x1="200" y1="0" x2="548" y2="0">'
        '<stop offset="0" stop-color="#a78bfa"/><stop offset="1" stop-color="#67e8f9"/></linearGradient>'
        '<radialGradient id="ssOut"><stop offset="0" stop-color="#ffffff"/><stop offset=".45" stop-color="#c4b5fd"/>'
        '<stop offset="1" stop-color="#22d3ee"/></radialGradient>'
        '<radialGradient id="ssGlow"><stop offset="0" stop-color="rgba(103,232,249,.45)"/>'
        '<stop offset="1" stop-color="rgba(103,232,249,0)"/></radialGradient></defs>',
    ]
    nodes = []
    for i, name in enumerate(names):
        t = i / (n - 1)
        y = 26 + t * (h - 52)
        x = 214 + 34 * math.sin(t * math.pi)  # gentle arc
        r = imp[name] / top
        sw = 0.6 + 5.2 * r
        op = 0.28 + 0.62 * r
        parts.append(f'<path class="edge" d="M{x:.1f},{y:.1f} C{x + 160:.1f},{y:.1f} {ox - 150:.1f},{oy:.1f} {ox - 20},{oy:.1f}" '
                     f'stroke-width="{sw:.2f}" opacity="{op:.2f}"><title>{theme.esc(FEATURE_BY_NAME[name].label)}: '
                     f'grouped mean |SHAP| {imp[name]:.4f}</title></path>')
        nodes.append((x, y, r, name))
    for x, y, r, name in nodes:
        label = theme.esc(FEATURE_BY_NAME[name].label)
        parts.append(f'<circle class="halo" cx="{x:.1f}" cy="{y:.1f}" r="{5 + 7 * r:.1f}"/>'
                     f'<circle class="node" cx="{x:.1f}" cy="{y:.1f}" r="{2.6 + 2.2 * r:.1f}"/>'
                     f'<text x="{x - 14:.1f}" y="{y + 4:.1f}" text-anchor="end">{label} '
                     f'<tspan class="v">{imp[name]:.3f}</tspan></text>')
    parts.append(f'<circle cx="{ox}" cy="{oy}" r="64" fill="url(#ssGlow)"/>'
                 f'<circle class="out-ring" cx="{ox}" cy="{oy}" r="22"/>'
                 f'<circle class="out-core" cx="{ox}" cy="{oy}" r="18"/>'
                 f'<text x="{ox}" y="{oy + 46}" text-anchor="middle">Logistic regression</text>'
                 f'<text class="v" x="{ox}" y="{oy + 62}" text-anchor="middle">one output · threshold 0.50</text>')
    parts.append("</svg>")
    return "".join(parts)


def research_figure(stem: str, key_suffix: str = "") -> None:
    """Show one exported notebook figure in a white frame, with its source and a PDF download."""
    title, source = rd.FIGURES[stem]
    try:
        png, pdf = rd.figure_path(stem, "png"), rd.figure_path(stem, "pdf")
    except rd.MissingResearchFile as exc:
        st.warning(str(exc))
        return
    with st.container(key=f"ss_fig_{stem}{key_suffix}"):
        st.image(str(png), use_container_width=True)
    c1, c2 = st.columns([3, 1.2], vertical_alignment="center")
    c1.caption(f"**{title}.** {source} of SleepSense_ML_Experiments-4.ipynb (static matplotlib export).")
    c2.download_button("PDF", pdf.read_bytes(), f"{stem}.pdf", "application/pdf",
                       key=f"dl_{stem}{key_suffix}", use_container_width=True)
