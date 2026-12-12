# Live demonstration guide (defence, Week 15)

## Before the panel (10 min earlier)
1. Laptop on mains power, Wi-Fi not required. Close heavy apps (they distort performance numbers).
2. Terminal, from the repository root:
   ```bash
   source .venv/bin/activate
   streamlit run app/main.py
   ```
3. Browser → http://localhost:8501 → full screen (F11 / ⌃⌘F). Turn on **Projector mode** in the sidebar.
4. Engineering → *Stress testing* → **Start API** (pre-warm). Run one Demo ramp to warm up, then return.
5. Open **Professor Demo Mode** (link in the sidebar and the page footer) at step 1. Keep `results/paper-*/REPORT_*.md` open in another window as backup evidence.
6. Backup: offline copy of the repository plus a screen recording (use only if the live demo fails).

## Core website demo: 5 minutes (Demo Mode, steps 1-5)
| Step | Time | Who | Say / do |
|---|---|---|---|
| 1 Introduce | 0:40 | Fotima | Problem, data (49,483 adults, 12.3% NRS), the three RQs |
| 2 Load profile | 0:30 | Aziza | "Synthetic person, not real. 13 inputs with the official Dryad codes." |
| 3 Predict | 0:30 | Aziza | Press **Run real ML prediction**. "The exported scikit-learn pipeline computed this live." |
| 4 Explain | 1:00 | Zuhra | Score ≠ probability (balanced weights). Recall 57.7%, precision 15.2%. Bars = exact log-odds contributions, associations not causes |
| 5 Models & SHAP | 1:30 | Zuhra | Baseline 87.7% accuracy but 0 NRS detected. LR best ROC-AUC/F1. Top SHAP: exercise, physical activity, age, meals near bedtime |
| buffer | 0:50 | | Questions / navigation |

## Stress-test demo: 4 minutes (Demo Mode, steps 6-7)
| Time | Who | Say / do |
|---|---|---|
| 0:30 | Aziza | "Real HTTP requests to our FastAPI service. Concurrency doubles 1→64. SLO: P95 ≤ 250 ms, errors ≤ 1%. 5% malformed requests are injected and must be rejected with 422." |
| 0:30 | Aziza | Press **Start Stress Test**. The live KPIs update every second |
| 1:30 | Aziza | Explain while it runs: **latency** rises with concurrency (queueing, one worker, GIL). **Throughput** plateaus, so the server is saturated. **Memory** stays flat (stateless, 5 KB model). **Error rate** stays at 0 (injected bad requests are rejected, not failures) |
| 0:45 | Aziza | Read the breaking point from the status line, then the recovery check: it returns to normal at c = 1 |
| 0:45 | Aziza | Step 7: per-level table → **Download Telemetry CSV**. "Also saved automatically in results/ with the environment JSON." |

## Likely panel questions and short answers
- **Why this stack?** One language, and the exact pipeline is reused without conversion. FastAPI makes it testable as a real service (see docs/ARCHITECTURE.md).
- **Schema at 100× data?** There's no DB. Per-request cost is O(23) and stateless, so scale horizontally with more workers. Telemetry grows linearly; move it to Parquet or DuckDB.
- **Complexity?** Constant per prediction. The stress test costs O(total requests).
- **Baseline fair?** For ML: the majority class is the standard lower bound for imbalanced data, and RF and XGBoost were tuned for imbalance too. For systems: `/health` on the same server isolates the model and validation cost.
- **Where did it fail and why?** Report the measured breaking point. Cause: single uvicorn worker plus GIL plus a client on the same CPU, so requests queue. Fixes: more workers, a separate load machine.
- **Threats to validity?** Test-set reuse, uncalibrated scores, one population, client and server on one machine; the public cloud site is not the benchmark environment.
- **Data protection / AI use?** No personal data stored, synthetic demo, public anonymised dataset. AI use declared in docs/AI_ASSISTANCE_LOG.md.

## If something goes wrong
| Symptom | Fix |
|---|---|
| "API not running" | Press Start API. If that fails: `python -m uvicorn sleepsense.api:app --app-dir src --port 8765` |
| Port 8501 busy | `streamlit run app/main.py --server.port 8502` |
| Stress test slow | Use the Demo ramp preset. Press Stop Test (partial data is kept) |
| Page error | Reload the browser. The app keeps no state that matters |
