"""Build the paper's vector figures from files that are already in the repository.

Run from the repository root:  python paper/scripts/make_figures.py

Inputs (read-only, nothing is recomputed from the raw dataset):
  data/research/threshold_optimization.csv      notebook step 39 (out-of-fold training predictions)
  data/research/grouped_shap_importance.csv     notebook step 37
  data/research/shap_ranking_stability.csv      notebook step 38
  results/paper-20261210-042509-10ad/E2E3_aggregate_*.csv   benchmarks/run_all.py (local testbed)
Copied unchanged (notebook step 35, original matplotlib PDF exports):
  data/research/figures/roc_curves.pdf, data/research/figures/pr_curves.pdf
Drawn from the code structure (no data): fig_architecture.pdf, fig_flowchart.pdf
"""
from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / "data" / "research"
RUN_DIR = ROOT / "results" / "paper-20261210-042509-10ad"
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COL_W = 3.45  # IEEE single-column width in inches
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
BLUE, ORANGE, GREY, RED, GREEN = "#1f4e9c", "#d9822b", "#6b6b6b", "#b8312f", "#2e7d32"


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    preview = os.environ.get("FIG_PREVIEW_DIR")
    if preview:
        fig.savefig(Path(preview) / name.replace(".pdf", ".png"), dpi=200)
    plt.close(fig)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- data figures
def fig_threshold() -> None:
    df = pd.read_csv(RESEARCH / "threshold_optimization.csv")
    best = df.loc[df["F1-score"].idxmax(), "Threshold"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    ax.plot(df["Threshold"], df["Precision"], color=BLUE, lw=1.2, label="Precision")
    ax.plot(df["Threshold"], df["Recall"], color=ORANGE, lw=1.2, label="Recall")
    ax.plot(df["Threshold"], df["Specificity"], color=GREEN, lw=1.2, ls="-.", label="Specificity")
    ax.plot(df["Threshold"], df["F1-score"], color="black", lw=1.4, label="F1-score")
    ax.axvline(0.5, color=GREY, ls="--", lw=0.8)
    ax.axvline(best, color=RED, ls=":", lw=1.0)
    ax.text(0.505, 0.93, "0.50 (deployed)", color=GREY, fontsize=6.5, transform=ax.get_xaxis_transform())
    ax.text(best - 0.005, 0.80, f"{best:.2f} (max F1)", color=RED, fontsize=6.5, ha="right",
            transform=ax.get_xaxis_transform())
    ax.set_xlabel("Decision threshold on predicted probability")
    ax.set_ylabel("Score (out-of-fold, training set)")
    ax.set_xlim(0.30, 0.70)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center right", frameon=False, ncol=1)
    ax.grid(alpha=0.25, lw=0.4)
    save(fig, "fig_threshold.pdf")


def fig_grouped_shap() -> None:
    imp = pd.read_csv(RESEARCH / "grouped_shap_importance.csv")
    stab = pd.read_csv(RESEARCH / "shap_ranking_stability.csv")
    df = imp.merge(stab, on="Feature").sort_values("Importance")
    fig, ax = plt.subplots(figsize=(COL_W, 2.4))
    ax.barh(df["Feature"], df["Importance"], color=BLUE, height=0.65)
    for y, (v, r, s) in enumerate(zip(df["Importance"], df["Mean Rank"], df["Rank Std"])):
        ax.text(v + 0.0015, y, f"rank {r:.2f} $\\pm$ {s:.2f}", va="center", fontsize=6)
    ax.set_xlabel("Mean |grouped SHAP value| (log-odds), 500 test rows")
    ax.set_xlim(0, df["Importance"].max() * 1.42)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.25, lw=0.4)
    save(fig, "fig_grouped_shap.pdf")


def fig_stress() -> None:
    path = glob.glob(str(RUN_DIR / "E2E3_aggregate_*.csv"))[0]
    df = pd.read_csv(path)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 2.2))
    styles = {"/predict": (BLUE, "o", "POST /predict (validation + model)"),
              "/health": (ORANGE, "s", "GET /health (baseline, no model)")}
    for ep, (color, marker, label) in styles.items():
        d = df[df["endpoint"] == ep].sort_values("concurrency")
        a1.errorbar(d["concurrency"], d["p95_ms_mean"], yerr=d["p95_ms_sd"], color=color, marker=marker,
                    ms=3, lw=1.1, capsize=2, label=label)
        a2.errorbar(d["concurrency"], d["throughput_rps_mean"], yerr=d["throughput_rps_sd"], color=color,
                    marker=marker, ms=3, lw=1.1, capsize=2, label=label)
    a1.axhline(250, color=RED, ls="--", lw=0.9)
    a1.text(1.05, 270, "SLO: P95 = 250 ms", color=RED, fontsize=6.5)
    bp = df[(df["endpoint"] == "/predict") & (df["concurrency"] == 64)].iloc[0]
    a1.annotate("breaking point\n(c = 64, 5/5 repeats)", xy=(64, bp["p95_ms_mean"]), xytext=(2.2, 520),
                fontsize=6.5, arrowprops=dict(arrowstyle="->", lw=0.7))
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        ticks = sorted(df["concurrency"].unique())
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(int(t)) for t in ticks])
        ax.set_xlabel("Concurrent clients $c$")
        ax.grid(alpha=0.25, lw=0.4)
    a1.set_yscale("log")
    a1.set_ylabel("P95 latency (ms), mean $\\pm$ SD")
    a2.set_ylabel("Throughput (req/s), mean $\\pm$ SD")
    a1.legend(loc="lower right", frameon=False)
    a1.set_title("(a) Tail latency", loc="left")
    a2.set_title("(b) Throughput", loc="left")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_stress.pdf")


def copy_notebook_curves() -> None:
    for name in ("roc_curves.pdf", "pr_curves.pdf"):
        shutil.copyfile(RESEARCH / "figures" / name, OUT / name)
        print("copied", OUT / name)


# ------------------------------------------------------------- diagram helpers
def box(ax, x, y, w, h, text, fc="#eef2fa", ec=BLUE, fs=6.6, bold=False, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                                fc=fc, ec=ec, lw=0.8, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, p, q, text="", color="black", ls="-", fs=5.8, offset=(0, 0.012), rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.7, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    if text:
        ax.text((p[0] + q[0]) / 2 + offset[0], (p[1] + q[1]) / 2 + offset[1], text, ha="center",
                va="bottom", fontsize=fs, color=color)


def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 3.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # left column: offline ML stage, artifacts, browser user
    ax.add_patch(FancyBboxPatch((0.008, 0.655), 0.262, 0.335, boxstyle="round,pad=0.004", fc="#f6f6f6",
                                ec=GREY, lw=0.7, ls="--"))
    ax.text(0.016, 0.982, "Offline ML stage (notebook)", fontsize=6.4, color=GREY, va="top")
    box(ax, 0.025, 0.835, 0.228, 0.105, "Dryad CSV (49,483 × 61)\n13 baseline inputs, target 2015NRS")
    box(ax, 0.025, 0.675, 0.228, 0.115, "Stratified split, 5-fold CV,\ngrid search, ablations,\nSHAP, bootstrap")
    arrow(ax, (0.139, 0.835), (0.139, 0.79))
    box(ax, 0.025, 0.455, 0.228, 0.155, "Versioned artifacts\nmodel.joblib (4,954 B),\nmetadata, input schema,\n16 CSVs, 7 figures",
        fc="#fff6e8", ec=ORANGE)
    arrow(ax, (0.139, 0.675), (0.139, 0.61), "export", offset=(0.03, -0.012))
    box(ax, 0.025, 0.285, 0.228, 0.12, "Browser user (HTTP/HTTPS):\nform input, charts,\nStart/Stop stress test", fc="white", ec=GREY)
    # runtime host
    ax.add_patch(FancyBboxPatch((0.30, 0.275), 0.695, 0.715, boxstyle="round,pad=0.004", fc="#fbfcff", ec=BLUE,
                                lw=0.8))
    ax.text(0.31, 0.982, "Runtime host (one machine, or one container in Deployment B)", fontsize=6.4, color=BLUE,
            va="top")
    box(ax, 0.32, 0.79, 0.29, 0.15, "Streamlit UI (port 8501)\n7 pages: assessment, research lab,\nexplainable AI, performance lab,\nabout, demo mode")
    box(ax, 0.68, 0.79, 0.30, 0.15, "FastAPI + uvicorn service\n1 worker, port 8765\n/predict   /health   /metrics")
    ax.add_patch(FancyBboxPatch((0.32, 0.445), 0.29, 0.30, boxstyle="round,pad=0.004", fc="#eef6ee", ec=GREEN,
                                lw=0.8))
    ax.text(0.465, 0.735, "Core package  src/sleepsense", ha="center", va="top", fontsize=6.5, fontweight="bold")
    subs = ["validation\n13 fields, bounds,\ncodes, range warnings", "inference\nModelService,\nthreshold 0.5",
            "explain\nexact linear\ncontributions", "perf\nStressRunner,\ntelemetry"]
    for i, t in enumerate(subs):
        bx = 0.338 + (i % 2) * 0.139
        by = 0.585 if i < 2 else 0.462
        box(ax, bx, by, 0.115, 0.095, t, fc="white", ec=GREEN, fs=5.7)
    box(ax, 0.68, 0.445, 0.30, 0.20, "Load generator (benchmarks/run_all.py)\nthread pool, c = 1, 2, ..., 256\nfixed seed, 300 requests per level,\n5 repeats; fault injection, timeouts",
        fc="white", ec=GREY)
    box(ax, 0.32, 0.29, 0.66, 0.10, "results/: raw per-request CSV, per-level summaries, memory samples, environment JSON\n"
        "logs/: rotating application log", fc="#f6f6f6", ec=GREY, fs=6.0)
    arrow(ax, (0.61, 0.865), (0.68, 0.865), "HTTP")
    arrow(ax, (0.465, 0.79), (0.465, 0.745))
    arrow(ax, (0.72, 0.79), (0.61, 0.70), "calls", offset=(0.012, 0.0))
    arrow(ax, (0.83, 0.645), (0.83, 0.79), "HTTP load", offset=(0.035, -0.01))
    arrow(ax, (0.465, 0.445), (0.465, 0.39), "logs", offset=(0.022, -0.012))
    arrow(ax, (0.83, 0.445), (0.83, 0.39), "telemetry", offset=(0.04, -0.012))
    arrow(ax, (0.253, 0.53), (0.32, 0.53), "load +\nverify", offset=(0.0, 0.01))
    arrow(ax, (0.253, 0.37), (0.32, 0.82), "", rad=-0.25)
    # deployment strip
    box(ax, 0.008, 0.02, 0.47, 0.21, "", fc="white", ec=BLUE)
    ax.text(0.243, 0.215, "Deployment A: local testbed (all reported performance numbers)", ha="center", va="top",
            fontsize=6.4, fontweight="bold")
    ax.text(0.243, 0.10, "Apple M2, 8 logical CPUs, 8 GB RAM, macOS 26.6.2,\nPython 3.13.5; client and server on one host,\nloopback network (127.0.0.1)",
            ha="center", va="center", fontsize=6.0)
    box(ax, 0.525, 0.02, 0.47, 0.21, "", fc="white", ec=ORANGE)
    ax.text(0.76, 0.215, "Deployment B: Streamlit Community Cloud (public demo)", ha="center", va="top",
            fontsize=6.4, fontweight="bold")
    ax.text(0.76, 0.10, "https://sleepsense.streamlit.app, Python 3.12, shared container;\nUI and API in one container, redeployed from GitHub main;\nnot used for the reported benchmarks",
            ha="center", va="center", fontsize=6.0)
    save(fig, "fig_architecture.pdf")


def fig_flowchart() -> None:
    fig, ax = plt.subplots(figsize=(COL_W, 3.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    cx, w, h = 0.325, 0.63, 0.072
    steps = [
        (0.925, "POST /predict  (JSON body, 13 fields)", "#eef2fa"),
        (0.805, "Validate all fields, collect errors E: unknown,\nmissing, non-finite, bounds, codes, SBP ≤ DBP", "#eef2fa"),
        (0.685, "Any errors in E?", "#fff6e8"),
        (0.565, "Blank FPG / HbA1c → NaN (median imputed)\nvalue outside training range → warning", "#eef2fa"),
        (0.445, "Build 1-row DataFrame: training column\norder and dtypes", "#eef2fa"),
        (0.325, "Pipeline: impute → scale / one-hot (23)\n→ LR: p = σ(wᵀφ(x) + b)", "#eef6ee"),
        (0.205, "ŷ = 1[p > 0.5],  z = logit(p)\nexact per-feature contributions", "#eef6ee"),
        (0.085, "HTTP 200: probability, label, warnings,\nresearch-use disclaimer", "#eef2fa"),
    ]
    for y, t, fc in steps:
        box(ax, cx - w / 2, y - h / 2, w, h, t, fc=fc, ec=BLUE, fs=5.9)
    for (y1, *_), (y2, *_) in zip(steps, steps[1:]):
        arrow(ax, (cx, y1 - h / 2), (cx, y2 + h / 2), "no" if y1 == 0.685 else "", offset=(0.03, -0.01))
    ex = 0.845
    box(ax, ex - 0.13, 0.635, 0.26, 0.10, "HTTP 422\nper-field errors\n(no model call)", fc="#fdecea", ec=RED, fs=5.9)
    arrow(ax, (cx + w / 2, 0.685), (ex - 0.13, 0.685), "yes", color=RED)
    box(ax, ex - 0.13, 0.275, 0.26, 0.10, "HTTP 503 model\nunavailable, or\nHTTP 500 (logged)", fc="#fdecea",
        ec=RED, fs=5.9)
    arrow(ax, (cx + w / 2, 0.325), (ex - 0.13, 0.325), "error", color=RED)
    save(fig, "fig_flowchart.pdf")


if __name__ == "__main__":
    fig_threshold()
    fig_grouped_shap()
    fig_stress()
    copy_notebook_curves()
    fig_architecture()
    fig_flowchart()
