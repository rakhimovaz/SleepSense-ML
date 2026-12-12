"""Registry of StreamlitPage objects, so views can link to each other, and the in-page section switcher."""
from __future__ import annotations

import streamlit as st

PAGES: dict[str, "st.navigation"] = {}


def go(slug: str) -> None:
    st.switch_page(PAGES[slug])


def sections(key: str, options: list[str]) -> str:
    """Pill switcher for the sections of one page. Only the chosen section is drawn; one is always selected."""
    last = f"{key}_last"
    current = st.session_state.get(last, options[0])
    st.session_state.setdefault(key, current)

    def _keep_one() -> None:  # a second click on the active pill would otherwise deselect it
        if st.session_state[key] is None:
            st.session_state[key] = st.session_state.get(last, options[0])
        st.session_state[last] = st.session_state[key]

    with st.container(key=f"ss_sections_{key}"):
        st.segmented_control("Section", options, key=key, on_change=_keep_one, label_visibility="collapsed")
    return st.session_state[key] or current
