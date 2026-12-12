"""Home: what SleepSense is, who it was built for, and where to go next."""
from __future__ import annotations

import streamlit as st

from ui import nav, theme


def render() -> None:
    with st.container(key="ss_hero"):
        theme.html("""<div class="ss-hero"><div class="ss-moon" aria-hidden="true"></div>
            <span class="ss-eyebrow">University research prototype</span>
            <h1><span class="l1">Understand the science</span><span class="l2">behind your sleep.</span></h1>
            <p class="lead">Some people sleep for a full night and still wake up tired. SleepSense is a student research
            project that tests whether a routine health check-up can help predict this one year later. Try the model on an
            example profile, see what influenced its answer, and learn how far it can be trusted.</p></div>""")
        with st.container(key="ss_hero_actions"):
            # Page links switch pages in the browser in one step (a button would need a rerun first).
            for col, key, slug, label in zip(st.columns(2), ("ss_cta_primary", "ss_cta_secondary"),
                                             ("assessment", "research"),
                                             ("Explore Sleep Assessment", "Explore Research")):
                with col, st.container(key=key):
                    if slug in nav.PAGES:
                        st.page_link(nav.PAGES[slug], label=label, use_container_width=True)
        theme.html("""<p class="ss-hero-note"><b>For research and education only.</b> SleepSense is not a medical device and
            does not assess your sleep health. It was built with check-up data from adults aged 41–74 in Japan.</p>""")

    theme.section("How it works")
    steps = [
        ("Answer 13 questions", "Age, a few check-up measurements and everyday habits. You can load an example profile "
                                "instead."),
        ("See the model's output", "A trained model places the profile in one of two groups: waking up unrefreshed is "
                                   "predicted, or not predicted."),
        ("Understand the reasons", "See which answers moved the score up or down, and why a single result is only weak "
                                   "evidence."),
    ]
    for col, (i, (t, b)) in zip(st.columns(3), enumerate(steps, 1)):
        with col:
            theme.card(t, b, step=i)
