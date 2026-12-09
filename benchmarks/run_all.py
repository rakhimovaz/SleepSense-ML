"""One-command, reproducible performance evaluation for the paper.

    python -m benchmarks.run_all            # full run (≈ 3-6 min on a laptop)
    python -m benchmarks.run_all --quick    # smoke run (≈ 1 min)

Steps
  E1  Model inference benchmark: batch sizes 1/10/100/1000, R repeats each (in-process)
  E2  End-to-end stress ramp on POST /predict: concurrency 1→256, K independent repeats
  E3  Baseline ramp on GET /health (same framework, no validation/model): isolates model+validation cost
  E4  Diagnostic, fault injection: 20 % malformed requests at concurrency 8 (must all be rejected with 422)
  E5  Diagnostic, timeout sensitivity: tight client timeouts at concurrency 32

Outputs (results/):  raw CSVs for every request, per-level summaries, environment JSON,
aggregate tables, vector figures (PDF + SVG) and REPORT_<run>.md.
The API runs as a separate uvicorn process, as in deployment.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402

from sleepsense import config  # noqa: E402
from sleepsense.inference import get_service  # noqa: E402
from sleepsense.perf import (StressConfig, StressRunner, environment_info, new_run_id,  # noqa: E402
                             run_inference_benchmark, save_csv)


def start_api(port: int) -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "sleepsense.api:app", "--app-dir", str(ROOT / "src"),
                             "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"], cwd=ROOT)
    for _ in range(80):
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=0.5).ok:
                return proc
        except requests.RequestException:
            time.sleep(0.25)
    proc.terminate()
    raise SystemExit("API did not start")


def ramp(base_url: str, endpoint: str, levels, n, label, **kw) -> StressRunner:
    r = StressRunner(StressConfig(base_url=base_url, endpoint=endpoint, levels=tuple(levels), requests_per_level=n,
                                  stop_on_break=False, label=label, **kw))
    r.start()
    r.join()
    r.save(OUT)
    print(f"  {label}: {r.status} · {r.message}")
    return r


def aggregate(levels: pd.DataFrame) -> pd.DataFrame:
    ramp_ = levels[levels["phase"] == "ramp"]
    g = ramp_.groupby(["endpoint", "concurrency"])
    out = g.agg(n_repeats=("run_id", "nunique"),
                mean_ms_mean=("mean_ms", "mean"), mean_ms_sd=("mean_ms", "std"),
                p95_ms_mean=("p95_ms", "mean"), p95_ms_sd=("p95_ms", "std"),
                p99_ms_mean=("p99_ms", "mean"),
                throughput_rps_mean=("throughput_rps", "mean"), throughput_rps_sd=("throughput_rps", "std"),
                error_rate_mean=("error_rate", "mean"), errors_total=("n_errors", "sum"),
                requests_total=("n_requests", "sum"), server_rss_mb_max=("server_rss_mb_max", "max"),
                slo_breached_runs=("slo_breached", "sum")).reset_index()
    return out


def figures(bench: pd.DataFrame, agg: pd.DataFrame, run_id: str) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "font.family": "serif", "figure.dpi": 150})
    figdir = OUT / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.bar(bench["batch_size"].astype(str), bench["mean_ms"], yerr=bench["sd_ms"], capsize=3, color="#7c6bd6")
    ax.set_xlabel("Batch size (rows)")
    ax.set_ylabel("Latency per call (ms)")
    ax.set_title(f"Model inference latency (mean ± SD, n={int(bench['n_runs'].iloc[0])})")
    fig.tight_layout()
    paths += _save(fig, figdir / f"fig_inference_latency_{run_id}")

    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for ep, color, marker in [("/predict", "#7c6bd6", "o"), ("/health", "#0e7490", "s")]:
        sub = agg[agg["endpoint"] == ep]
        if len(sub):
            ax.errorbar(sub["concurrency"], sub["p95_ms_mean"], yerr=sub["p95_ms_sd"], marker=marker, ms=3,
                        capsize=2, color=color, label=f"P95 {ep}")
            ax.plot(sub["concurrency"], sub["mean_ms_mean"], ls="--", color=color, lw=1, label=f"mean {ep}")
    ax.axhline(config.DEFAULT_SLO_P95_MS, color="#c2410c", ls=":", lw=1, label="SLO")
    _conc_axis(ax, agg)
    ax.set_yscale("log")
    ax.set_xlabel("Concurrent clients")
    ax.set_ylabel("Latency (ms)")
    ax.legend(fontsize=6, ncol=1, loc="upper left", framealpha=0.9)
    ax.set_title("End-to-end latency under load")
    fig.tight_layout()
    paths += _save(fig, figdir / f"fig_stress_latency_{run_id}")

    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for ep, color in [("/predict", "#7c6bd6"), ("/health", "#0e7490")]:
        sub = agg[agg["endpoint"] == ep]
        if len(sub):
            ax.errorbar(sub["concurrency"], sub["throughput_rps_mean"], yerr=sub["throughput_rps_sd"], marker="o",
                        ms=3, capsize=2, color=color, label=ep)
    _conc_axis(ax, agg)
    ax.set_xlabel("Concurrent clients")
    ax.set_ylabel("Throughput (req/s)")
    ax.legend(fontsize=7)
    ax.set_title("Throughput (mean ± SD)")
    fig.tight_layout()
    paths += _save(fig, figdir / f"fig_stress_throughput_{run_id}")
    plt.close("all")
    return paths


def _conc_axis(ax, agg: pd.DataFrame) -> None:
    from matplotlib.ticker import NullFormatter, ScalarFormatter
    ax.set_xscale("log", base=2)
    ax.set_xticks(sorted(agg["concurrency"].unique()))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", labelsize=7)


def _save(fig, stem: Path) -> list[Path]:
    out = []
    for ext in ("pdf", "svg"):
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p, bbox_inches="tight")
        out.append(p)
    return out


def md_table(df: pd.DataFrame, floatfmt: int = 2) -> str:
    df = df.copy()
    for c in df.select_dtypes("float").columns:
        df[c] = df[c].map(lambda v: f"{v:.{floatfmt}f}")
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.to_numpy())


def main() -> None:
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller workload for a smoke test")
    ap.add_argument("--bench-repeats", type=int, default=30)
    ap.add_argument("--stress-repeats", type=int, default=5)
    ap.add_argument("--requests-per-level", type=int, default=300)
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--replot", type=Path, help="only redraw figures from an existing results/paper-* folder")
    args = ap.parse_args()
    if args.replot:
        OUT = args.replot.resolve()
        rid = OUT.name
        bench = pd.read_csv(OUT / f"E1_benchmark_summary_{rid}.csv")
        agg = pd.read_csv(OUT / f"E2E3_aggregate_{rid}.csv")
        print("\n".join(str(p) for p in figures(bench, agg, rid)))
        return
    if args.quick:
        args.bench_repeats, args.stress_repeats, args.requests_per_level = 10, 2, 100
    levels = (1, 2, 4, 8, 16, 32, 64) if args.quick else (1, 2, 4, 8, 16, 32, 64, 128, 256)

    run_id = new_run_id("paper")
    OUT = config.RESULTS_DIR / run_id
    OUT.mkdir(parents=True, exist_ok=True)
    env = environment_info()
    env["args"] = vars(args)
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))
    print(f"Run {run_id} → {OUT}")

    print("E1 model inference benchmark")
    raw, bench = run_inference_benchmark(get_service(), (1, 10, 100, 1000), args.bench_repeats)
    save_csv(raw, "E1_benchmark_raw", run_id, OUT)
    save_csv(bench, "E1_benchmark_summary", run_id, OUT)

    proc = start_api(args.port)
    base = f"http://127.0.0.1:{args.port}"
    try:
        runners: list[StressRunner] = []
        for k in range(1, args.stress_repeats + 1):
            print(f"E2/E3 stress repeat {k}/{args.stress_repeats}")
            runners.append(ramp(base, "/predict", levels, args.requests_per_level, f"E2-predict-r{k}", seed=42 + k))
            runners.append(ramp(base, "/health", levels, args.requests_per_level, f"E3-health-r{k}", seed=42 + k))
        print("E4 fault injection")
        e4 = ramp(base, "/predict", (8,), 500, "E4-fault-injection", invalid_fraction=0.2)
        print("E5 timeout sensitivity")
        e5 = [ramp(base, "/predict", (32,), 300, f"E5-timeout-{t}", timeout_s=t, recovery_requests=20)
              for t in (0.05, 0.1, 0.25, 1.0)]
    finally:
        proc.terminate()
        proc.wait(10)

    levels_df = pd.concat([r.summaries() for r in runners], ignore_index=True)
    save_csv(levels_df, "E2E3_levels_all_repeats", run_id, OUT)
    agg = aggregate(levels_df)
    save_csv(agg, "E2E3_aggregate", run_id, OUT)
    bp = pd.DataFrame([{"run_id": r.run_id, "endpoint": r.cfg.endpoint,
                        "breaking_point_concurrency": (r.breaking_point or {}).get("concurrency"),
                        "reason": (r.breaking_point or {}).get("reason", "not reached in tested range"),
                        "recovered": (r.recovery or {}).get("recovered")} for r in runners])
    save_csv(bp, "E2E3_breaking_points", run_id, OUT)
    e4s = e4.summaries()
    e5s = pd.concat([r.summaries().assign(timeout_s=r.cfg.timeout_s) for r in e5], ignore_index=True)
    save_csv(e5s, "E5_timeout_summary", run_id, OUT)
    figs = figures(bench, agg, run_id)

    cols = ["concurrency", "n_repeats", "mean_ms_mean", "mean_ms_sd", "p95_ms_mean", "p95_ms_sd",
            "throughput_rps_mean", "throughput_rps_sd", "errors_total", "requests_total", "server_rss_mb_max"]
    report = [
        f"# SleepSense performance report: {run_id}",
        "All values are measured by `benchmarks/run_all.py`. Raw per-request data are in this folder.",
        "## Environment", "```json", json.dumps(env, indent=2), "```",
        f"## E1 Model inference (in-process, n = {args.bench_repeats} runs per batch size)",
        md_table(bench[["batch_size", "n_runs", "mean_ms", "sd_ms", "p50_ms", "p95_ms", "throughput_rows_s_mean",
                        "rss_mb_max", "tracemalloc_peak_mb"]], 3),
        f"## E2 End-to-end POST /predict ({args.stress_repeats} repeats × {args.requests_per_level} requests per level)",
        md_table(agg[agg["endpoint"] == "/predict"][cols]),
        "## E3 Baseline GET /health (same server, no validation or model)",
        md_table(agg[agg["endpoint"] == "/health"][cols]),
        f"## Breaking points (SLO: P95 ≤ {config.DEFAULT_SLO_P95_MS:.0f} ms and error rate ≤ "
        f"{config.DEFAULT_SLO_ERROR_RATE:.0%})", md_table(bp),
        "## E4 Fault injection (20% malformed requests, concurrency 8)",
        md_table(e4s[["phase", "concurrency", "n_requests", "n_ok", "n_rejected_as_expected", "n_errors",
                      "mean_ms", "p95_ms"]]),
        "## E5 Timeout sensitivity (concurrency 32)",
        md_table(e5s[["timeout_s", "phase", "n_requests", "n_ok", "n_errors", "n_timeouts", "error_rate",
                      "p95_ms"]], 3),
        "## Figures", *[f"- {p.name}" for p in figs],
    ]
    (OUT / f"REPORT_{run_id}.md").write_text("\n\n".join(report))
    print(f"Done. Report: {OUT / f'REPORT_{run_id}.md'}")


OUT: Path = config.RESULTS_DIR

if __name__ == "__main__":
    main()
