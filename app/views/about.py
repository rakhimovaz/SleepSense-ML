"""About Us: team, contributions, university and repository."""
from __future__ import annotations

import streamlit as st

from sleepsense import config
from ui import theme

TEAM = [
    ("Zuhra Rahimova", "Machine Learning",
     "Data preparation, model training and tuning, evaluation, SHAP, exported ML package."),
    ("Fotima Rahimova", "Research Paper & Presentation",
     "IEEE paper (IMRaD), literature review, figures, presentation and narrative."),
    ("Aziza Hamidova", "Web Application, Integration, Testing & Engineering",
     "Application architecture, model integration, validation, automated tests, benchmark and stress "
     "harness, telemetry, documentation."),
]


def render() -> None:
    theme.page_header("About Us", "The team behind SleepSense",
                      "SleepSense is a student research project at Central Asian University. It studies non-restorative "
                      "sleep, which means waking up feeling unrefreshed, in middle-aged and older adults.")
    for col, (name, role, body) in zip(st.columns(3), TEAM):
        with col:
            theme.html(f'<div class="ss-card"><h4>{theme.esc(name)}</h4><p class="ss-role">{theme.esc(role)}</p>'
                       f'<p>{theme.esc(body)}</p></div>')
    theme.section("The project")
    st.markdown(
        "**Title:** Machine Learning-Based Prediction of Non-Restorative Sleep in Middle-Aged and Older Adults Using "
        "Lifestyle and Health Data  \n"
        "**University:** Central Asian University  \n"
        "**Course:** Scientific Research and Communication (4-SRC-10-804)  \n"
        f"**Source code:** [{config.GITHUB_URL.removeprefix('https://')}]({config.GITHUB_URL})")
    theme.disclaimer()
