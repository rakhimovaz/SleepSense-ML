"""Home: full-screen hero, verified research statistics, how it works, inside the model."""
from __future__ import annotations

import streamlit as st

from sleepsense import research_data as rd
from ui import nav, theme, visuals


def _stats() -> str:
    """Four headline numbers, each read from the exported research files."""
    s = rd.dataset_summary()
    fm = rd.load("final_model_metrics.csv").set_index("Model")
    ci = rd.load("bootstrap_confidence_intervals.csv").set_index("Metric")
    lr = fm.loc["Logistic Regression"]
    cards = [
        (f"{int(s['Total records']):,}", "health check-up records",
         f"adults aged {s['Age range (years)']} · Dryad, Hidaka et al. 2020"),
        (s["Model features"], "routine 2014 variables", "6 measurements · 7 lifestyle habits"),
        (f"{lr['ROC-AUC']:.3f}", "test ROC-AUC",
         f"95% CI {ci.loc['ROC-AUC', '95% CI Lower']:.3f}–{ci.loc['ROC-AUC', '95% CI Upper']:.3f} · chance = 0.500"),
        (f"{lr['Recall']:.1%}", "of NRS cases detected",
         f"precision {lr['Precision']:.1%} · n = {int(s['Testing samples']):,} test records"),
    ]
    return "".join(f'<div class="ss-stat"><div class="v">{theme.esc(v)}</div><div class="l">{theme.esc(label)}</div>'
                   f'<div class="s">{theme.esc(sub)}</div></div>' for v, label, sub in cards)


def render() -> None:
    try:
        stats = _stats()
    except (rd.MissingResearchFile, KeyError) as exc:
        stats = ""
        st.warning(f"Research statistics unavailable: {exc}")

    with st.container(key="ss_hero"):
        theme.html("""<div class="ss-hero"><div class="ss-moon" aria-hidden="true"></div>
            <span class="ss-eyebrow">SleepSense · Research prototype</span>
            <h1><span class="l1">Understanding Sleep.</span><span class="l2">Powered by Science.</span></h1>
            <p class="lead">Can a routine annual health check-up tell us who will wake up feeling unrefreshed a year
            later? SleepSense tests an interpretable machine-learning model on Japanese check-up data and shows,
            openly, what it can and cannot do.</p></div>""")
        with st.container(key="ss_hero_actions"):
            # Page links switch pages in the browser in one step (a button would need a rerun first).
            b1, b2 = st.columns(2)
            for col, key, slug, label, icon in [(b1, "ss_cta_primary", "assessment", "Start Assessment", ":material/arrow_forward:"),
                                                (b2, "ss_cta_secondary", "research", "Explore Research", ":material/science:")]:
                with col, st.container(key=key):
                    if slug in nav.PAGES:
                        st.page_link(nav.PAGES[slug], label=label, icon=icon, use_container_width=True)
        if stats:
            theme.html(f'<div class="ss-stats">{stats}</div>')
        theme.html('<a class="ss-scroll" href="#how-sleepsense-works">SCROLL TO EXPLORE ↓</a>')

    st.markdown('<div id="how-sleepsense-works"></div>', unsafe_allow_html=True)
    theme.section("How SleepSense works",
                  "Four steps, from thirteen numbers and answers to an explained, uncalibrated model score.")
    steps = [
        ("Enter 2014 data", "Age, gender, BMI, blood pressure, glucose, HbA1c and six lifestyle habits."),
        ("Validate", "Every value is checked against the exported input schema and plausible ranges."),
        ("Predict", "The team's trained logistic-regression pipeline scores the profile at the 0.50 threshold."),
        ("Explain", "Each variable's exact contribution to the score is shown, with the model's limits."),
    ]
    for col, (i, (t, b)) in zip(st.columns(4), enumerate(steps, 1)):
        with col:
            theme.card(t, b, step=i)

    theme.section("Inside the model",
                  "Thirteen routine variables, one transparent logistic-regression output. Lines are drawn "
                  "with the width of each variable's grouped SHAP importance.")
    _, mid, _ = st.columns([0.08, 1, 0.08])
    with mid:
        try:
            theme.html(f'<div class="ss-card ss-viz">{visuals.constellation_svg()}</div>')
        except rd.MissingResearchFile as exc:
            st.warning(str(exc))
    st.write("")
    _findings()

    theme.section("Explore the research")
    cards = [("research", "Research Lab", "Model comparison, cross-validation, class imbalance, threshold analysis, "
              "gender subgroups and bootstrap confidence intervals."),
             ("explainable-ai", "Explainable AI", "Grouped SHAP importance, its stability, model coefficients and an "
              "exact explanation of any single prediction."),
             ("performance", "Performance Lab", "Live inference benchmark and HTTP stress test, kept apart from the "
              "locally measured results reported in the paper.")]
    for col, (slug, title, body) in zip(st.columns(3), cards):
        with col:
            theme.card(title, body)
            if slug in nav.PAGES:
                st.page_link(nav.PAGES[slug], label=f"Open {title}", icon=":material/arrow_forward:")
    st.write("")
    theme.disclaimer()


def _findings() -> None:
    try:
        g = rd.shap_grouped()
        ranks, runs = rd.shap_stability()
        fm = rd.load("final_model_metrics.csv").set_index("Model")
        smote = rd.load("smote_comparison.csv").set_index("Model")
        meta = rd.model_metadata()
    except rd.MissingResearchFile as exc:
        st.warning(str(exc))
        return
    from sleepsense.schema import FEATURE_BY_NAME
    top4 = ", ".join(FEATURE_BY_NAME[n].label.lower() for n in g["original"].head(4))
    lr, base = fm.loc["Logistic Regression"], fm.loc["Baseline"]
    items = [
        ("Modest but real signal",
         f"Test ROC-AUC {lr['ROC-AUC']:.3f} against {base['ROC-AUC']:.3f} for the majority baseline, "
         f"which is {base['Accuracy']:.1%} accurate yet detects no NRS cases."),
        ("What the model relies on", f"Largest grouped SHAP importance: {top4}."),
        ("Stable explanations",
         f"Feature ranking across {len(runs)} bootstrap resamples: mean Spearman ρ "
         f"{runs['Spearman Correlation'].mean():.4f} (minimum {runs['Spearman Correlation'].min():.4f})."),
        ("Imbalance handled simply",
         f"Class weighting (CV ROC-AUC {smote.loc['LR with class weighting', 'ROC-AUC']:.3f}) matched or beat "
         f"SMOTENC ({smote.loc['LR with SMOTENC', 'ROC-AUC']:.3f}). Decision threshold fixed at "
         f"{meta['default_threshold']:.2f}."),
    ]
    for col, (title, body) in zip(st.columns(4), items):
        with col:
            theme.card(title, body)
