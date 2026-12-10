"""Build the 12-slide defense deck. Every number comes from data/research/*.csv or
results/paper-20261210-042509-10ad/ (same sources as the paper).

Run:  python presentation/build_deck.py   (needs python-pptx 1.0.2)
"""
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
OUT = HERE / "SRC_Presentation_SleepSense.pptx"

NAVY = RGBColor(0x14, 0x1B, 0x3D)
VIOLET = RGBColor(0x6C, 0x5C, 0xE7)
LAV = RGBColor(0xEC, 0xE8, 0xFF)
CYAN = RGBColor(0x0E, 0x9F, 0xB5)
INK = RGBColor(0x22, 0x26, 0x3A)
MUTED = RGBColor(0x5B, 0x61, 0x78)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREYBAR = RGBColor(0xB8, 0xBC, 0xC8)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None):
    """runs: str, or list of paragraphs; a paragraph is str or list of (text, opts) tuples."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(0.04))
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(6)
        parts = para if isinstance(para, list) else [(para, {})]
        for t, o in parts:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return tb


def title(slide, t, sub=None, dark=False):
    text(slide, 0.6, 0.35, 12.1, 0.8, t, size=34, bold=True, font=HEAD, color=WHITE if dark else NAVY,
         name="Title")
    if sub:
        text(slide, 0.6, 1.08, 12.1, 0.45, sub, size=16, color=LAV if dark else MUTED, name="Subtitle")


def card(slide, x, y, w, h, fill=LAV, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.08
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    return s


def badge(slide, x, y, label, fill=VIOLET, d=0.55, size=16):
    s = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.name = BODY
    r.font.color.rgb = WHITE
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE


def stat(slide, x, y, w, big, label, color=VIOLET, big_size=40):
    text(slide, x, y, w, 0.8, big, size=big_size, bold=True, font=HEAD, color=color)
    text(slide, x, y + 0.8, w, 0.7, label, size=14, color=MUTED)


def footer(slide, n, dark=False):
    text(slide, 0.6, 7.0, 9, 0.35, "SleepSense · Central Asian University · SRC 4-SRC-10-804", size=10,
         color=LAV if dark else MUTED)
    text(slide, 11.9, 7.0, 0.8, 0.35, str(n), size=10, color=LAV if dark else MUTED, align=PP_ALIGN.RIGHT)


def style_chart(chart, legend=True):
    chart.font.size = Pt(12)
    chart.font.name = BODY
    chart.font.color.rgb = INK
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(12)


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


# 1 ---------------------------------------------------------------- title
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
moon = s.shapes.add_shape(MSO_SHAPE.MOON, Inches(11.2), Inches(0.8), Inches(1.0), Inches(1.6))
moon.fill.solid(); moon.fill.fore_color.rgb = LAV; moon.line.fill.background(); moon.rotation = 180
for (x, y) in [(10.4, 1.0), (10.0, 2.1), (12.4, 2.6), (9.6, 0.6), (12.6, 0.5)]:
    st = s.shapes.add_shape(MSO_SHAPE.STAR_5_POINT, Inches(x), Inches(y), Inches(0.16), Inches(0.16))
    st.fill.solid(); st.fill.fore_color.rgb = WHITE; st.line.fill.background()
text(s, 0.8, 0.9, 8.5, 0.5, "SleepSense · The Science of a Better Night", size=18, color=LAV)
text(s, 0.8, 1.6, 10.0, 2.6, "Machine Learning-Based Prediction of Non-Restorative Sleep in Middle-Aged and Older Adults Using Lifestyle and Health Data",
     size=36, bold=True, font=HEAD, color=WHITE)
text(s, 0.8, 4.6, 11, 1.4, [
    [("Zuhra Rahimova", {"bold": True, "color": WHITE}), ("  ML and data analysis", {"color": LAV})],
    [("Fotima Rahimova", {"bold": True, "color": WHITE}), ("  literature, paper and presentation", {"color": LAV})],
    [("Aziza Hamidova", {"bold": True, "color": WHITE}), ("  web app, integration, testing", {"color": LAV})],
], size=18)
text(s, 0.8, 6.3, 11, 0.5, "Central Asian University · Scientific Research and Communication · Final exam, December 2026",
     size=14, color=LAV)
notes(s, "Presenter: Fotima. Introduce the team and roles (30 s). Live app: sleepsense.streamlit.app; repository: github.com/rakhimovaz/SleepSense-ML.")

# 2 ---------------------------------------------------------------- problem and RQs
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "Can checkup data predict next year's sleep?",
      "NRS = waking unrefreshed. Earlier studies of this cohort report associations, not prediction.")
rqs = [("RQ1", "How accurately can supervised models predict subsequent NRS from baseline lifestyle and health data?"),
       ("RQ2", "How do preprocessing, feature selection, and algorithm choice affect classification of the imbalanced target?"),
       ("RQ3", "Which baseline variables contribute most to model predictions according to explainability methods?")]
for i, (k, q) in enumerate(rqs):
    y = 1.85 + i * 1.25
    card(s, 0.6, y, 7.4, 1.05)
    badge(s, 0.8, y + 0.25, k, size=13)
    text(s, 1.55, y + 0.1, 6.3, 0.9, q, size=16, anchor=MSO_ANCHOR.MIDDLE)
card(s, 8.5, 1.85, 4.25, 3.55, fill=NAVY)
text(s, 8.75, 2.0, 3.8, 3.3, [
    [("Why it is hard", {"bold": True, "color": WHITE, "size": 20, "font": HEAD})],
    [("Only 12.26% of records are positive, so accuracy is misleading.", {"color": LAV})],
    [("Inputs must come from 2014 only, and fitting must happen inside the training data, to avoid leakage.", {"color": LAV})],
    [("Scores need explanations to be useful to researchers.", {"color": LAV})],
], size=15)
text(s, 0.6, 5.75, 12.1, 0.9, [[("General objective: ", {"bold": True}),
     ("build and evaluate a reproducible, explainable predictor of the 2015 outcome from 2014 data, and deploy it as a tested research prototype.", {})]],
     size=16)
footer(s, 2)
notes(s, "Presenter: Fotima (1.5 min). Problem, gap from literature, the three approved research questions.")

# 3 ---------------------------------------------------------------- data and method
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "Data and leakage-aware method", "Hidaka et al. (2020), Dryad, Fukushima checkups 2014 → 2015")
stats = [("49,483", "participants, 61 columns"), ("13", "baseline inputs from 2014"),
         ("12.26%", "positive (NRS present in 2015)"), ("9,897", "held-out test records (20%)")]
for i, (b, l) in enumerate(stats):
    stat(s, 0.6 + i * 3.1, 1.7, 2.9, b, l)
steps = ["Stratified 80/20 split, seed 42", "Pipeline: median/mode impute, scale, one-hot (23 features)",
         "Majority baseline, LR, Random Forest, XGBoost", "5-fold CV; grid search for LR (C = 0.001)",
         "Ablations: weighting, SMOTENC, selection, scaling, threshold", "Test once; 1,000-sample bootstrap CIs; SHAP"]
for i, t in enumerate(steps):
    col, row = i % 3, i // 3
    x, y = 0.6 + col * 4.1, 3.65 + row * 1.45
    card(s, x, y, 3.85, 1.2)
    badge(s, x + 0.18, y + 0.32, str(i + 1), fill=CYAN, size=14)
    text(s, x + 0.9, y + 0.08, 2.85, 1.05, t, size=15, anchor=MSO_ANCHOR.MIDDLE)
footer(s, 3)
notes(s, "Presenter: Zuhra (1 min). Inputs: gender, age, BMI, SBP, DBP, FPG, HbA1c, smoking, exercise, physical activity, meals, drinking frequency, alcohol intake. Every transformer is fitted inside the training folds only.")

# 4 ---------------------------------------------------------------- architecture
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "System architecture and deployment",
      "Versioned model artifacts served by FastAPI; Streamlit dashboard; automated load harness")
pic = s.shapes.add_picture(str(HERE / "assets" / "fig_architecture.png"), Inches(0.6), Inches(1.6), width=Inches(12.1))
pic.name = "Architecture diagram"
footer(s, 4)
notes(s, "Presenter: Aziza (1 min). Offline notebook exports model, metadata and schema. At start-up the service checks feature order, classes and threshold. Local testbed = all reported numbers; Streamlit Cloud = public demo only.")

# 5 ---------------------------------------------------------------- live demo
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
title(s, "Live demo: sleepsense.streamlit.app", "5-minute walkthrough of the MVP, then a live stress test", dark=True)
demo = [("1", "Assessment", "Load demo profile, predict: probability, label, research-use notice"),
        ("2", "Validation", "Enter SBP below DBP or an invalid code: clear per-field errors, no crash"),
        ("3", "Explanation", "Exact per-input contributions that sum to the model's logit"),
        ("4", "Research Lab", "Test metrics, CV, confusion matrices, ablations, subgroups"),
        ("5", "Explainable AI", "Grouped SHAP ranking and bootstrap stability"),
        ("6", "Performance Lab", "Start/Stop stress test: live latency, throughput, memory, errors")]
for i, (n, h, d) in enumerate(demo):
    col, row = i % 2, i // 2
    x, y = 0.6 + col * 6.2, 1.75 + row * 1.55
    card(s, x, y, 5.9, 1.3, fill=RGBColor(0x23, 0x2C, 0x5C))
    badge(s, x + 0.2, y + 0.37, n, fill=VIOLET, size=14)
    text(s, x + 0.95, y + 0.1, 4.8, 1.15, [[(h, {"bold": True, "color": WHITE, "size": 18})],
                                           [(d, {"color": LAV, "size": 15})]])
footer(s, 5, dark=True)
notes(s, "Presenter: Aziza leads, all members speak (5 min). Pre-warm the app before the session. Backup: local run with streamlit run app/main.py.")

# 6 ---------------------------------------------------------------- RQ1
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "RQ1: modest but real signal above the baseline",
      "Held-out test set, n = 9,897 (1,214 positive), threshold 0.5")
cd = CategoryChartData()
cd.categories = ["Majority", "Logistic Regression", "Random Forest", "XGBoost"]
cd.add_series("ROC-AUC", (0.500, 0.583, 0.546, 0.577))
cd.add_series("Average precision", (0.123, 0.157, 0.140, 0.158))
cd.add_series("Recall", (0.000, 0.577, 0.001, 0.537))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.65), Inches(7.7), Inches(5.1), cd)
ch = gf.chart
style_chart(ch)
for ser, col in zip(ch.series, (VIOLET, CYAN, GREYBAR)):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = col
pl = ch.plots[0]; pl.gap_width = 60; pl.has_data_labels = True
pl.data_labels.number_format = "0.00"; pl.data_labels.number_format_is_linked = False
pl.data_labels.font.size = Pt(11); pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
ch.value_axis.maximum_scale = 0.7; ch.value_axis.has_major_gridlines = False
ch.value_axis.tick_labels.font.size = Pt(12); ch.category_axis.tick_labels.font.size = Pt(12)
stat(s, 8.8, 1.7, 3.9, "0.583", "LR ROC-AUC, 95% CI 0.568–0.600 (chance = 0.500)")
stat(s, 8.8, 3.35, 3.9, "0.877 vs 0", "majority baseline accuracy vs its recall", color=RED, big_size=34)
stat(s, 8.8, 4.95, 3.9, "0.577 / 0.549", "LR recall / specificity", color=CYAN, big_size=34)
footer(s, 6)
notes(s, "Presenter: Zuhra (1 min). AP 0.157 vs prevalence 0.123. Random Forest flags only 4 of 9,897 records. 5-fold CV ROC-AUC: LR 0.575±0.006, XGB 0.562±0.007, RF 0.536±0.007.")

# 7 ---------------------------------------------------------------- RQ2
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "RQ2: class weighting matters most",
      "One factor changed at a time on tuned LR, 5-fold CV on the training split")
rows = [("Variant", "Recall", "F1", "ROC-AUC", "AP"),
        ("Reference: class weighting", "0.572", "0.235", "0.575", "0.157"),
        ("No class weighting", "0.000", "0.000", "0.574", "0.157"),
        ("SMOTENC oversampling", "0.540", "0.229", "0.561", "0.149"),
        ("Top 50% features (ANOVA F)", "0.575", "0.235", "0.574", "0.157"),
        ("Without standardization", "0.567", "0.235", "0.574", "0.157")]
tbl = s.shapes.add_table(len(rows), 5, Inches(0.6), Inches(1.75), Inches(7.6), Inches(3.6)).table
tbl.columns[0].width = Inches(3.6)
for j in range(1, 5):
    tbl.columns[j].width = Inches(1.0)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tbl.cell(i, j); c.text = v
        p = c.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        f = p.runs[0].font; f.size = Pt(15); f.name = BODY; f.bold = i == 0
        f.color.rgb = WHITE if i == 0 else INK
        c.fill.solid(); c.fill.fore_color.rgb = NAVY if i == 0 else (LAV if i % 2 else WHITE)
card(s, 8.6, 1.75, 4.15, 1.55)
text(s, 8.8, 1.85, 3.8, 1.4, [[("Model family", {"bold": True, "size": 18, "color": NAVY})],
     [("CV ROC-AUC: LR 0.575 ≥ XGBoost 0.562 > RF 0.536", {})]], size=15)
card(s, 8.6, 3.5, 4.15, 1.85)
text(s, 8.8, 3.6, 3.8, 1.7, [[("Threshold", {"bold": True, "size": 18, "color": NAVY})],
     [("F1 peaks at 0.49 (0.2368) vs 0.2354 at 0.50; deployed model keeps 0.50", {})]], size=15)
text(s, 0.6, 5.65, 12.1, 1.1, [[("By gender code (test): ", {"bold": True}),
     ("code 1 recall 0.478, specificity 0.638, AUC 0.577; code 2 recall 0.659, specificity 0.446, AUC 0.571.", {})]],
     size=15)
footer(s, 7)
notes(s, "Presenter: Zuhra (1 min). Grid search chose C = 0.001 (CV AUC 0.5745 vs 0.5741 at C = 1). Only LR was tuned; RF and XGBoost used fixed settings (stated as a limitation).")

# 8 ---------------------------------------------------------------- RQ3
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "RQ3: exercise, activity and age drive the model",
      "Mean |grouped SHAP| for LR, 500 test rows, log-odds units")
feats = [("2014smoking", 0.003), ("2014BMI", 0.006), ("2014DBP", 0.012), ("2014FPG", 0.016), ("2014DF", 0.018),
         ("2014AI", 0.020), ("2014HbA1c", 0.028), ("2014SBP", 0.035), ("gender", 0.042), ("2014meals", 0.051),
         ("2014Age", 0.076), ("2014PA (activity)", 0.094), ("2014EX (exercise)", 0.107)]
cd = CategoryChartData()
cd.categories = [f for f, _ in feats]
cd.add_series("Mean |grouped SHAP|", [v for _, v in feats])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.6), Inches(7.6), Inches(5.2), cd)
ch = gf.chart; style_chart(ch, legend=False)
ser = ch.series[0]; ser.format.fill.solid(); ser.format.fill.fore_color.rgb = VIOLET
pl = ch.plots[0]; pl.gap_width = 45; pl.has_data_labels = True
pl.data_labels.number_format = "0.000"; pl.data_labels.number_format_is_linked = False
pl.data_labels.font.size = Pt(11); pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
ch.value_axis.has_major_gridlines = False; ch.value_axis.visible = False; ch.value_axis.maximum_scale = 0.13
ch.category_axis.tick_labels.font.size = Pt(12)
stat(s, 8.7, 1.8, 4.0, "ρ = 0.9999", "mean Spearman correlation over 100 bootstrap resamples (min 0.9945)")
stat(s, 8.7, 3.5, 4.0, "11 of 13", "variables kept the same rank in every resample; only AI and DF swapped")
card(s, 8.7, 5.25, 4.05, 1.35, fill=LAV)
text(s, 8.9, 5.32, 3.7, 1.2, "Association, not causation: SHAP explains the model's behaviour, not the effect of changing a habit.",
     size=14, color=NAVY)
footer(s, 8)
notes(s, "Presenter: Fotima (1 min). Stability resamples explained rows for one fitted model; it does not test stability across folds or seeds.")

# 9 ---------------------------------------------------------------- stress test
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "Stress test: breaks at 64 clients, no errors",
      "Local testbed (Apple M2), 5 repeats × 300 requests/level; SLO: P95 ≤ 250 ms, errors ≤ 1%")
conc = ["1", "2", "4", "8", "16", "32", "64", "128", "256"]
cd = CategoryChartData(); cd.categories = conc
cd.add_series("/predict P95 (ms)", (5.67, 11.50, 23.09, 43.22, 98.29, 167.62, 355.09, 632.69, 1171.55))
cd.add_series("/health P95 (ms), baseline", (1.15, 1.65, 2.70, 5.87, 11.57, 23.80, 30.30, 33.15, 31.08))
cd.add_series("SLO 250 ms", (250,) * 9)
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.6), Inches(1.65), Inches(7.9), Inches(5.1), cd)
ch = gf.chart; style_chart(ch)
for ser, col in zip(ch.series, (VIOLET, CYAN, RED)):
    ser.format.line.color.rgb = col; ser.format.line.width = Pt(2.25); ser.smooth = False
    ser.marker.format.fill.solid(); ser.marker.format.fill.fore_color.rgb = col
    ser.marker.format.line.color.rgb = col
from pptx.enum.chart import XL_MARKER_STYLE  # noqa: E402
ch.series[2].marker.style = XL_MARKER_STYLE.NONE
ch.value_axis.has_major_gridlines = True
ch.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE5, 0xEC)
ch.value_axis.tick_labels.font.size = Pt(12); ch.category_axis.tick_labels.font.size = Pt(12)
ch.category_axis.has_title = True; ch.category_axis.axis_title.text_frame.text = "Concurrent clients"
ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
stat(s, 9.0, 1.7, 3.8, "c* = 64", "breaking point in 5 of 5 repeats (P95 355 ± 18 ms)")
stat(s, 9.0, 3.3, 3.8, "0 / 13,500", "failed /predict requests up to 256 clients", color=CYAN, big_size=36)
stat(s, 9.0, 4.9, 3.8, "≈ 231 req/s", "throughput plateau from c = 32; /health baseline ≈ 1,850–1,990", color=NAVY, big_size=36)
footer(s, 9)
notes(s, "Presenter: Aziza (live stress test, 4 min). After every ramp, 50 requests at c = 1 met the SLO again. Little's law check at c = 64: 232 req/s × 0.264 s ≈ 61 requests in the system. On the shared free cloud container the numbers are lower; the paper reports only the local run.")

# 10 --------------------------------------------------------------- diagnostics
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "Diagnostics: faults are rejected, not crashed",
      "Fault injection (E4) and timeout sensitivity (E5) on the same testbed")
cols = [("Fault injection", "20% malformed requests at c = 8", [("500", "requests sent"), ("112", "malformed requests rejected with HTTP 422"), ("0", "errors; P95 40.4 ms")]),
        ("Short timeouts", "client timeout 0.05 s or 0.10 s at c = 32", [("299 / 300", "requests timed out at each setting"), ("15 / 20", "recovery probes still failed after 0.05 s"), ("Likely cause", "server still works on requests the client abandoned")]),
        ("Adequate timeouts", "client timeout 0.25 s or 1.0 s at c = 32", [("0 / 300", "errors at each setting"), ("173 ms", "P95 latency"), ("20 / 20", "recovery probes succeeded")])]
for i, (h, sub, items) in enumerate(cols):
    x = 0.6 + i * 4.15
    card(s, x, 1.75, 3.9, 4.95, fill=LAV)
    text(s, x + 0.25, 1.85, 3.45, 0.5, h, size=20, bold=True, font=HEAD, color=NAVY)
    text(s, x + 0.25, 2.35, 3.45, 0.6, sub, size=14, color=MUTED)
    for k, (b, l) in enumerate(items):
        y = 3.05 + k * 1.2
        text(s, x + 0.25, y, 3.45, 0.5, b, size=24, bold=True, font=HEAD, color=VIOLET if i != 1 else RED)
        text(s, x + 0.25, y + 0.5, 3.45, 0.6, l, size=14)
footer(s, 10)
notes(s, "Presenter: Aziza (1 min). The 'likely cause' on the middle card is a hypothesis, not a measured result. Error handling: invalid input → 422 with per-field messages; model unavailable → 503; unexpected error → 500 logged without stack trace to the client.")

# 11 --------------------------------------------------------------- conclusions and limitations
s = prs.slides.add_slide(BLANK); bg(s, WHITE)
title(s, "What we found, and what limits it")
ans = [("RQ1", "LR ROC-AUC 0.583 [0.568, 0.600]: above chance, too weak for individual decisions."),
       ("RQ2", "Class weighting is essential; LR ≥ XGBoost > RF; SMOTENC, selection and scaling add nothing."),
       ("RQ3", "Exercise, physical activity and age rank highest, with a very stable ranking."),
       ("System", "Stable to 256 clients with no errors; SLO holds to 32 and breaks at 64.")]
for i, (k, t) in enumerate(ans):
    y = 1.4 + i * 1.12
    badge(s, 0.6, y + 0.12, k if k != "System" else "Sys", fill=VIOLET if k != "System" else CYAN, d=0.65, size=13)
    text(s, 1.45, y, 6.4, 1.0, t, size=16, anchor=MSO_ANCHOR.MIDDLE)
card(s, 8.3, 1.4, 4.45, 5.3, fill=NAVY)
text(s, 8.55, 1.55, 4.0, 5.0, [
    [("Threats to validity", {"bold": True, "color": WHITE, "size": 20, "font": HEAD})],
    [("Test set was also used in early exploration", {"color": LAV})],
    [("Only LR was tuned; single seed", {"color": LAV})],
    [("One prefecture, one year pair; no external validation", {"color": LAV})],
    [("Single-item self-reported outcome; uncalibrated scores", {"color": LAV})],
    [("Load test on one host over loopback", {"color": LAV})],
], size=15)
text(s, 0.6, 6.0, 7.5, 0.8, [[("Next: ", {"bold": True}), ("external validation, calibration, richer predictors, multi-worker serving.", {})]], size=15)
footer(s, 11)
notes(s, "Presenter: Fotima (1.5 min). Authors: adjust these one-line answers to match the Discussion you write in the paper.")

# 12 --------------------------------------------------------------- contribution and AI
s = prs.slides.add_slide(BLANK); bg(s, NAVY)
title(s, "Contribution statement and AI use", dark=True)
people = [("Zuhra Rahimova", "ML lead: data audit, preprocessing, model training and tuning, ablations, SHAP, exported model package."),
          ("Fotima Rahimova", "Research lead: literature review, research questions, IEEE paper, presentation."),
          ("Aziza Hamidova", "Engineering lead: web app, FastAPI service, integration, tests, benchmark harness, deployment.")]
for i, (n, d) in enumerate(people):
    y = 1.35 + i * 1.25
    card(s, 0.6, y, 7.6, 1.05, fill=RGBColor(0x23, 0x2C, 0x5C))
    text(s, 0.85, y + 0.08, 7.2, 0.95, [[(n, {"bold": True, "color": WHITE, "size": 18})], [(d, {"color": LAV, "size": 14})]])
card(s, 8.6, 1.35, 4.15, 3.55, fill=RGBColor(0x23, 0x2C, 0x5C))
text(s, 8.85, 1.45, 3.7, 3.4, [
    [("Generative AI use", {"bold": True, "color": WHITE, "size": 18, "font": HEAD})],
    [("Claude (Anthropic) assisted with app code, tests, benchmark harness, LaTeX framework and figures.", {"color": LAV})],
    [("It did not train the model or produce any measurement. Details: docs/AI_ASSISTANCE_LOG.md.", {"color": LAV})],
], size=14)
text(s, 0.6, 5.3, 12.1, 1.2, [
    [("Live app: ", {"bold": True, "color": WHITE}), ("sleepsense.streamlit.app", {"color": LAV})],
    [("Repository: ", {"bold": True, "color": WHITE}), ("github.com/rakhimovaz/SleepSense-ML", {"color": LAV})],
    [("Thank you. Questions?", {"bold": True, "color": WHITE, "size": 20, "font": HEAD})],
], size=16)
footer(s, 12, dark=True)
notes(s, "All members. Authors must confirm the contribution wording and the AI statement before submission (required by the guideline).")

prs.save(OUT)
print("saved", OUT)
