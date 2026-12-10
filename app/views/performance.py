"""Performance Lab: real model benchmark + real HTTP stress test with live telemetry."""
from __future__ import annotations

import json
import os
import platform
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from sleepsense import config
from sleepsense.inference import ModelLoadError, get_service
from sleepsense.perf import StressConfig, StressRunner, run_inference_benchmark, save_csv
from ui import theme
from ui.server import get_server

PRESETS = {
    "Demo ramp (200 requests per level)": dict(levels=(1, 2, 4, 8, 16, 32, 64), requests_per_level=200, stop_on_break=True),
    "Standard ramp (500 requests per level)": dict(levels=(1, 2, 4, 8, 16, 32, 64), requests_per_level=500, stop_on_break=True),
    "Beyond-peak (up to 256)": dict(levels=(1, 2, 4, 8, 16, 32, 64, 128, 256), requests_per_level=300,
                                    stop_on_break=False),
}
ALL_LEVELS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


# =============================================================================== API control
def api_panel() -> bool:
    server = get_server()
    healthy = server.healthy()
    c1, c2, c3 = st.columns([2.2, 1, 1])
    with c1:
        dot = "🟢" if healthy else "🔴"
        st.markdown(f"**Inference API** {dot} `{config.API_BASE_URL}` "
                    + ("running" if healthy else "not running"))
    if not healthy and c2.button("Start API", type="primary", use_container_width=True):
        with st.spinner("Starting uvicorn and loading the model…"):
            ok = server.start()
        (st.success if ok else st.error)("API started" if ok else "API failed to start: see logs/api_server.log")
        st.rerun()
    if healthy and server.managed and c3.button("Stop API", use_container_width=True):
        server.stop()
        st.rerun()
    return healthy


# =============================================================================== benchmark
def benchmark_panel() -> None:
    st.markdown("Times the **model pipeline only** (preprocessing + logistic regression) in this process, "
                "on fixed synthetic batches. No HTTP and no validation: this isolates model cost.")
    c1, c2 = st.columns(2)
    sizes = c1.multiselect("Batch sizes (rows)", [1, 10, 100, 1000, 5000], default=[1, 10, 100, 1000])
    repeats = c2.slider("Repeats per batch size", 10, 100, 30, step=10)
    if st.button("Start Benchmark", type="primary", disabled=not sizes):
        try:
            service = get_service()
        except ModelLoadError as exc:
            st.error(str(exc))
            return
        bar = st.progress(0.0, "Warming up…")
        raw, summary = run_inference_benchmark(service, tuple(sorted(sizes)), repeats,
                                               progress=lambda f, m: bar.progress(min(f, 1.0), m))
        bar.empty()
        run_id = summary["run_id"].iloc[0]
        save_csv(raw, "benchmark_raw", run_id)
        save_csv(summary, "benchmark_summary", run_id)
        st.session_state["bench"] = (raw, summary)
        st.toast(f"Benchmark saved to results/ ({run_id})")
    if "bench" in st.session_state:
        raw, summary = st.session_state["bench"]
        show_benchmark(raw, summary)


def show_benchmark(raw: pd.DataFrame, summary: pd.DataFrame) -> None:
    one = summary[summary["batch_size"] == summary["batch_size"].min()].iloc[0]
    k = st.columns(4)
    with k[0]:
        theme.kpi("Mean latency", f"{one.mean_ms:.2f} ms", f"batch {int(one.batch_size)} · n = {int(one.n_runs)}")
    with k[1]:
        theme.kpi("P95 latency", f"{one.p95_ms:.2f} ms", f"SD {one.sd_ms:.2f} ms")
    with k[2]:
        best = summary.loc[summary["throughput_rows_s_mean"].idxmax()]
        theme.kpi("Peak throughput", f"{best.throughput_rows_s_mean:,.0f}", f"rows/s at batch {int(best.batch_size)}")
    with k[3]:
        theme.kpi("Memory", f"{summary['rss_mb_max'].max():.0f} MB",
                  f"process RSS · traced peak {summary['tracemalloc_peak_mb'].max():.2f} MB")
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Bar(x=summary["batch_size"].astype(str), y=summary["mean_ms"], marker_color=theme.VIOLET,
                               error_y=dict(type="data", array=summary["sd_ms"], color=theme.LAVENDER),
                               hovertemplate="batch %{x}: %{y:.3f} ms<extra></extra>"))
        fig.update_layout(title="Latency per call (mean ± SD)", xaxis_title="Batch size (rows)", yaxis_title="ms")
        theme.chart(fig, 330)
    with b:
        fig = go.Figure(go.Scatter(x=summary["batch_size"], y=summary["throughput_rows_s_mean"], mode="lines+markers",
                                   line=dict(color=theme.CYAN, width=3), marker=dict(size=10),
                                   hovertemplate="batch %{x}: %{y:,.0f} rows/s<extra></extra>"))
        fig.update_layout(title="Throughput", xaxis=dict(type="log", title="Batch size (rows, log)"),
                          yaxis=dict(type="log", title="rows / s (log)"))
        theme.chart(fig, 330)
    st.dataframe(summary.drop(columns=["run_id"]).round(4), hide_index=True, use_container_width=True)
    d1, d2 = st.columns(2)
    run_id = summary["run_id"].iloc[0]
    d1.download_button("Download raw benchmark CSV", raw.to_csv(index=False), f"benchmark_raw_{run_id}.csv",
                       "text/csv", use_container_width=True)
    d2.download_button("Download summary CSV", summary.to_csv(index=False), f"benchmark_summary_{run_id}.csv",
                       "text/csv", use_container_width=True)


# =============================================================================== stress test
def stress_controls(api_ok: bool, compact: bool = False) -> None:
    runner: StressRunner | None = st.session_state.get("stress_runner")
    running = runner is not None and not runner.done
    preset = st.selectbox("Workload preset", list(PRESETS), key="stress_preset", disabled=running)
    p = PRESETS[preset]
    if compact:
        levels, n_req, stop_on_break = p["levels"], p["requests_per_level"], p["stop_on_break"]
        endpoint, timeout, slo_p95, slo_err, invalid = "/predict", 2.0, config.DEFAULT_SLO_P95_MS, config.DEFAULT_SLO_ERROR_RATE, 0.05
        st.caption(f"Concurrency {list(levels)} · {n_req} requests/level · SLO P95 ≤ {slo_p95:.0f} ms, errors ≤ 1% · "
                   "5% malformed requests injected (must be rejected with HTTP 422).")
    else:
        with st.expander("Workload settings (bounded)", expanded=False):
            c1, c2, c3 = st.columns(3)
            levels = tuple(sorted(c1.multiselect("Concurrency levels (parallel clients)", ALL_LEVELS,
                                                 default=list(p["levels"]), disabled=running)))
            n_req = c2.slider("Requests per level", 50, config.MAX_REQUESTS_PER_LEVEL, p["requests_per_level"], 50,
                              disabled=running)
            timeout = c3.slider("Request timeout (s)", 0.5, config.MAX_TIMEOUT_S, 2.0, 0.5, disabled=running)
            c4, c5, c6 = st.columns(3)
            slo_p95 = c4.slider("SLO: P95 latency ≤ (ms)", 50, 2000, int(config.DEFAULT_SLO_P95_MS), 50, disabled=running)
            slo_err = c5.slider("SLO: error rate ≤ (%)", 0.0, 10.0, config.DEFAULT_SLO_ERROR_RATE * 100, 0.5,
                                disabled=running) / 100
            invalid = c6.slider("Fault injection: malformed requests (%)", 0, 50, 5, 5, disabled=running) / 100
            c7, c8 = st.columns(2)
            endpoint = c7.radio("Endpoint", ["/predict", "/health"], horizontal=True, disabled=running,
                                help="/health has no model work: use it as the framework-overhead baseline.")
            stop_on_break = c8.toggle("Stop at breaking point", p["stop_on_break"], disabled=running)
    active = _active_run()
    busy = active is not None and active is not runner and not active.done
    b1, b2, _ = st.columns([1, 1, 2])
    if b1.button("Start Stress Test", type="primary", disabled=running or busy or not api_ok or not levels,
                 use_container_width=True, key=f"start_stress_{compact}"):
        cfg = StressConfig(levels=levels, requests_per_level=n_req, timeout_s=timeout, slo_p95_ms=float(slo_p95),
                           slo_error_rate=slo_err, invalid_fraction=invalid if endpoint == "/predict" else 0.0,
                           endpoint=endpoint, stop_on_break=stop_on_break, label="ui-stress")
        runner = StressRunner(cfg)
        runner.start()
        _GLOBAL_RUN["runner"] = runner
        st.session_state["stress_runner"] = runner
        st.session_state["stress_saved"] = False
        st.rerun()
    if b2.button("Stop Test", disabled=not running, use_container_width=True, key=f"stop_stress_{compact}"):
        runner.stop()
    if busy:
        st.info("Another visitor's stress test is running. Only one runs at a time so results stay valid. "
                "Try again in a minute.")
    if not api_ok:
        st.caption("Start the API first: the stress test measures the real HTTP service end to end.")


@st.cache_resource
def _shared_state() -> dict:
    """Process-wide state shared by all browser sessions (one stress test at a time)."""
    return {"runner": None}


_GLOBAL_RUN: dict = {}


def _active_run() -> StressRunner | None:
    global _GLOBAL_RUN
    _GLOBAL_RUN = _shared_state()
    return _GLOBAL_RUN.get("runner")


def stress_live() -> None:
    runner: StressRunner | None = st.session_state.get("stress_runner")
    if runner is None:
        st.caption("No stress test yet.")
        return
    interval = 1.0 if not runner.done else None
    st.fragment(run_every=interval)(_stress_view)()


def _stress_view() -> None:
    runner: StressRunner = st.session_state["stress_runner"]
    if runner.done and not st.session_state.get("stress_saved"):
        runner.save()
        st.session_state["stress_saved"] = True
    rec, lv, mem = runner.records(), runner.summaries(), runner.memory()
    elapsed = time.time() - (runner.started_at or time.time())
    state_icon = {"running": "🟣 running", "stopping": "🟠 stopping", "finished": "🟢 finished",
                  "stopped": "🟠 stopped by user", "failed": "🔴 failed"}.get(runner.status, runner.status)
    st.markdown(f"**Status:** {state_icon} · run `{runner.run_id}` · {elapsed:,.0f} s"
                + (f" · current concurrency **{runner.current_level}**" if not runner.done else ""))
    if runner.done:
        (st.error if runner.status == "failed" else st.success)(runner.message)

    n = len(rec)
    ok = int((rec["outcome"] == "ok").sum()) if n else 0
    rej = int((rec["outcome"] == "rejected_as_expected").sum()) if n else 0
    err = int((rec["outcome"] == "error").sum()) if n else 0
    lat = rec.loc[rec["outcome"] == "ok", "latency_ms"].to_numpy() if n else np.array([])
    last = lv.iloc[-1] if len(lv) else None
    k = st.columns(6)
    with k[0]:
        theme.kpi("Requests", f"{n:,}", f"{ok:,} ok · {rej:,} rejected as expected")
    with k[1]:
        theme.kpi("Failed", f"{err:,}", f"error rate {err / n:.2%}" if n else "error rate –")
    with k[2]:
        theme.kpi("Mean latency", f"{lat.mean():.1f} ms" if lat.size else "–", "successful requests, all levels")
    with k[3]:
        theme.kpi("P95 latency", f"{np.percentile(lat, 95):.1f} ms" if lat.size else "–", "successful requests")
    with k[4]:
        theme.kpi("Throughput", f"{last.throughput_rps:,.0f} rps" if last is not None else "–",
                  f"last level (c = {int(last.concurrency)})" if last is not None else "")
    with k[5]:
        rss = mem["server_rss_mb"].dropna() if len(mem) else pd.Series(dtype=float)
        theme.kpi("Server memory", f"{rss.iloc[-1]:.0f} MB" if len(rss) else "–",
                  f"peak {rss.max():.0f} MB (RSS)" if len(rss) else "")

    if len(lv):
        ramp = lv[lv["phase"] == "ramp"]
        a, b = st.columns(2)
        with a:
            fig = go.Figure()
            fig.add_scatter(x=ramp["concurrency"], y=ramp["mean_ms"], name="mean", mode="lines+markers",
                            line=dict(color=theme.VIOLET, width=3))
            fig.add_scatter(x=ramp["concurrency"], y=ramp["p95_ms"], name="P95", mode="lines+markers",
                            line=dict(color=theme.PINK, width=3))
            fig.add_hline(y=runner.cfg.slo_p95_ms, line=dict(color=theme.AMBER, dash="dash"),
                          annotation_text=f"SLO {runner.cfg.slo_p95_ms:.0f} ms", annotation_font_color=theme.AMBER)
            fig.update_layout(title="Latency vs concurrency", xaxis=dict(type="log", title="Concurrent clients (log₂)",
                                                                       tickvals=ALL_LEVELS), yaxis_title="ms")
            theme.chart(fig, 340)
        with b:
            fig = go.Figure(go.Bar(x=ramp["concurrency"].astype(str), y=ramp["throughput_rps"],
                                   marker_color=np.where(ramp["slo_breached"], theme.RED, theme.CYAN),
                                   customdata=ramp[["n_errors", "breach_reason"]].to_numpy(),
                                   hovertemplate="c = %{x}<br>%{y:.0f} req/s<br>errors %{customdata[0]}"
                                                 "<br>%{customdata[1]}<extra></extra>"))
            fig.update_layout(title="Throughput per level (red = SLO breached)", xaxis_title="Concurrent clients",
                              yaxis_title="requests / s")
            theme.chart(fig, 340)
    a, b = st.columns(2)
    with a:
        if n:
            tail = rec.tail(4000)
            t0 = rec["timestamp"].min()
            fig = go.Figure()
            for outcome, color in [("ok", theme.VIOLET), ("rejected_as_expected", theme.AMBER), ("error", theme.RED)]:
                sub = tail[tail["outcome"] == outcome]
                if len(sub):
                    fig.add_trace(go.Scattergl(x=sub["timestamp"] - t0, y=sub["latency_ms"], mode="markers",
                                               name=outcome, marker=dict(size=4, color=color, opacity=0.6)))
            fig.update_layout(title="Every request (live)", xaxis_title="seconds since start", yaxis_title="latency (ms)")
            theme.chart(fig, 320)
    with b:
        if len(mem):
            t0 = mem["timestamp"].min()
            fig = go.Figure(go.Scatter(x=mem["timestamp"] - t0, y=mem["server_rss_mb"], mode="lines",
                                       line=dict(color=theme.CYAN, width=3), name="server RSS"))
            fig.update_layout(title="API server memory (RSS, sampled every 0.5 s)", xaxis_title="seconds",
                              yaxis_title="MB")
            theme.chart(fig, 320)

    st.markdown("##### Test log")
    st.code("\n".join(runner.logs()[-14:]) or "…", language=None)
    if len(lv):
        st.dataframe(lv.drop(columns=["run_id"]).round(2), hide_index=True, use_container_width=True)
    if runner.done:
        d = st.columns(3)
        d[0].download_button("Download Telemetry CSV (every request)", rec.to_csv(index=False),
                             f"stress_requests_{runner.run_id}.csv", "text/csv", use_container_width=True)
        d[1].download_button("Download level summary CSV", lv.to_csv(index=False),
                             f"stress_levels_{runner.run_id}.csv", "text/csv", use_container_width=True)
        d[2].download_button("Download memory CSV", mem.to_csv(index=False),
                             f"stress_memory_{runner.run_id}.csv", "text/csv", use_container_width=True)
        st.caption(f"Also saved automatically to results/ (run id {runner.run_id}).")


def saved_runs() -> None:
    files = sorted(config.RESULTS_DIR.rglob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.caption("No saved telemetry yet.")
        return
    labels = {str(f.relative_to(config.RESULTS_DIR)): f for f in files}
    choice = st.selectbox("Saved telemetry file (results/)", list(labels))
    name = labels[choice].name
    df = pd.read_csv(labels[choice])
    st.dataframe(df.head(500), use_container_width=True, hide_index=True)
    st.download_button("Download this file", df.to_csv(index=False), name, "text/csv")


def render() -> None:
    theme.page_header("Performance Lab", "Measured, not simulated",
                      "Two separate measurements. The model benchmark times the ML pipeline alone. The stress test "
                      "sends real HTTP requests to the local inference API and raises concurrency step by step until "
                      "the service-level objective (SLO) is breached or the tested range ends.")
    environment_banner()
    tabs = st.tabs(["Reported results (local)", "Live model benchmark", "Live stress test", "Saved telemetry"])
    with tabs[0]:
        reported_results()
    with tabs[1]:
        live_notice()
        benchmark_panel()
    with tabs[2]:
        live_notice()
        api_ok = api_panel()
        stress_controls(api_ok)
        stress_live()
    with tabs[3]:
        saved_runs()
    with st.expander("Method notes and threats to validity"):
        st.markdown(
            "- Load generator and API run on the same machine over loopback, so the client competes for CPU. "
            "Results are a lower bound on server capacity.\n"
            "- uvicorn runs a single worker process; FastAPI runs sync endpoints in a thread pool, and the GIL limits "
            "parallel model execution.\n"
            "- Each level uses a fixed number of requests and a fixed random seed, so workloads are reproducible.\n"
            "- Latency is measured client-side with `time.perf_counter`, from send to full response, timeouts included.\n"
            "- The breaking point is the first level whose P95 latency or error rate breaks the SLO. "
            "A 'recovery' level at concurrency 1 then checks that the service returns to normal.\n"
            "- Use `python -m benchmarks.run_all` for the repeated runs reported in the paper.")


# =============================================================================== local vs cloud
# Kept in this module (not config.py) so a hot reload on Streamlit Cloud picks them up without a reboot.
# Streamlit Community Cloud mounts apps under /mount/src; live numbers are only comparable with the paper locally.
DEPLOYMENT = os.environ.get("SLEEPSENSE_DEPLOYMENT") or (
    "streamlit-cloud" if str(config.ROOT_DIR).startswith("/mount/src") else "local")
# The locally measured benchmark run reported in the paper (docs/ENVIRONMENT.md).
PAPER_RUN_ID = "paper-20261210-042509-10ad"


def _paper_dir():
    return config.RESULTS_DIR / PAPER_RUN_ID


def _paper_env() -> dict:
    path = _paper_dir() / "environment.json"
    return json.loads(path.read_text()) if path.exists() else {}


def environment_banner() -> None:
    env = _paper_env()
    if DEPLOYMENT == "streamlit-cloud":
        here = ("Streamlit Community Cloud", "shared, resource-limited container. Live numbers on this page measure that "
                "host and are NOT comparable with the paper.")
    else:
        here = (f"Local machine · {platform.machine()} · Python {platform.python_version()}",
                "live numbers measure this computer; compare with the paper only on the same hardware.")
    paper = (f"{env.get('cpu', 'unknown CPU')}, {env.get('logical_cpus', '?')} logical CPUs, "
             f"{env.get('ram_gb', '?')} GB RAM, Python {env.get('python', '?')}, loopback network")
    theme.html(f"""<div class="ss-env">
        <div class="ss-card"><h4><span class="ss-pill">Reported</span>Local benchmark (paper)</h4>
        <p>Run <code>{PAPER_RUN_ID}</code> on {theme.esc(paper)}. These are the numbers in the paper and in
        docs/ENVIRONMENT.md.</p></div>
        <div class="ss-card"><h4><span class="ss-pill cyan">Live</span>This page is running on</h4>
        <p><b>{theme.esc(here[0])}</b>: {theme.esc(here[1])}</p></div></div>""")


def live_notice() -> None:
    if DEPLOYMENT == "streamlit-cloud":
        st.warning("Live run on Streamlit Community Cloud: shared CPU, other apps and network effects influence the "
                   "numbers, and files saved to results/ are temporary. Use the Reported results tab for the paper.")


def reported_results() -> None:
    d = _paper_dir()
    try:
        e1 = pd.read_csv(next(d.glob("E1_benchmark_summary_*.csv")))
        agg = pd.read_csv(next(d.glob("E2E3_aggregate_*.csv")))
    except StopIteration:
        st.error(f"Reported benchmark files missing in results/{PAPER_RUN_ID}/")
        return
    one = e1[e1["batch_size"] == 1].iloc[0]
    pred = agg[agg["endpoint"] == "/predict"].sort_values("concurrency")
    c1 = pred[pred["concurrency"] == 1].iloc[0]
    breach = pred[pred["p95_ms_mean"] > config.DEFAULT_SLO_P95_MS]
    k = st.columns(4)
    with k[0]:
        theme.kpi("Model latency", f"{one.mean_ms:.2f} ms", f"pipeline only · batch 1 · n = {int(one.n_runs)}")
    with k[1]:
        theme.kpi("API latency", f"{c1.mean_ms_mean:.2f} ms", f"/predict mean at concurrency 1 · P95 {c1.p95_ms_mean:.2f} ms")
    with k[2]:
        theme.kpi("Peak throughput", f"{pred['throughput_rps_mean'].max():.0f} req/s", "/predict, mean of 5 repeats")
    with k[3]:
        first = int(breach["concurrency"].min()) if len(breach) else None
        theme.kpi("SLO breaking point", f"concurrency {first}" if first else "not reached",
                  f"P95 > {config.DEFAULT_SLO_P95_MS:.0f} ms · errors {int(pred['errors_total'].sum())}")
    st.write("")
    fig = go.Figure()
    for ep, color in [("/predict", theme.VIOLET), ("/health", theme.CYAN)]:
        sub = agg[agg["endpoint"] == ep].sort_values("concurrency")
        fig.add_scatter(x=sub["concurrency"], y=sub["p95_ms_mean"], name=f"{ep} P95", mode="lines+markers",
                        line=dict(color=color, width=2.6), marker=dict(size=8),
                        error_y=dict(type="data", array=sub["p95_ms_sd"], color=color, thickness=1.2),
                        hovertemplate=f"{ep}<br>concurrency %{{x}}<br>P95 %{{y:.1f}} ms<extra></extra>")
    xs = sorted(agg["concurrency"].unique())
    fig.add_scatter(x=[xs[0], xs[-1]], y=[config.DEFAULT_SLO_P95_MS] * 2, mode="lines", hoverinfo="skip",
                    name=f"SLO {config.DEFAULT_SLO_P95_MS:.0f} ms", line=dict(color=theme.AMBER, dash="dot", width=1.6))
    fig.update_layout(title="Locally measured P95 latency vs concurrency (mean ± SD of 5 repeats)",
                      xaxis=dict(type="log", title="Concurrent clients", dtick=0.30103), yaxis=dict(type="log", title="P95 latency (ms)"))
    theme.chart(fig, height=420)
    st.dataframe(pred.round(2), hide_index=True, use_container_width=True)
    report = d / f"REPORT_{PAPER_RUN_ID}.md"
    if report.exists():
        with st.expander("Full benchmark report (markdown, generated by benchmarks/run_all.py)"):
            st.markdown(report.read_text())
