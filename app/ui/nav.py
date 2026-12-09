"""Registry of StreamlitPage objects so views can link to each other with st.switch_page."""
from __future__ import annotations

import streamlit as st

PAGES: dict[str, "st.navigation"] = {}


def go(slug: str) -> None:
    st.switch_page(PAGES[slug])
