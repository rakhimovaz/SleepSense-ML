# Generative-AI assistance log (for the academic-integrity declaration)

**Tool:** Claude (Anthropic), used through the Claude Code desktop app. **Date:** 10 December 2026.
**Requested by:** Aziza Hamidova (web application, integration, testing and engineering).

## What the AI assistant did
| Area | AI contribution | Human inputs it relied on |
|---|---|---|
| Inspection | Read the team's notebook, exported model, metadata, result CSVs and the course guideline/marking sheets | Files supplied by the team |
| Codebook check | Retrieved the category-code meanings from the public Dryad dataset page | Dataset DOI from the notebook |
| Application code | Drafted `src/sleepsense/*`, `app/*`, `benchmarks/run_all.py` | Team's trained model (unchanged), design brief |
| Tests | Drafted the pytest suite (88 tests, 134 after the final integration) and ran it | n/a |
| Measurements | Ran the benchmark harness. All numbers in `results/` are real measurements produced by the code on the team laptop | n/a |
| Research tables | Transcribed printed notebook outputs into CSV (confusion matrices, feature-selection, scaling, bootstrap) and derived two confusion matrices arithmetically, documented in `data/research/PROVENANCE.md` | Notebook outputs by the ML team |
| Documentation | Drafted README, architecture/schema/environment docs, diagrams, demo guide, paper hand-off | n/a |

## Final integration and redesign (10 December 2026, same tool)
| Area | AI contribution | Human inputs it relied on |
|---|---|---|
| Deployment diagnosis | Found that the Cloud app ran a Python version without scikit-learn 1.6.1 wheels; added deployment notes to README | Error report from the team |
| ML package sync | Copied the final model, metadata, input schema, result CSVs and figures unchanged; replaced the transcribed tables; rasterised PDF figures to PNG | `SleepSense_FINAL_ML_Package.zip`, `SleepSense_ML_Experiments-4.ipynb` |
| Verification | Wrote `tests/test_final_package.py` (model hash, threshold, schema, metric consistency) | n/a |
| Code | Training-range warnings from `input_schema.json`; metadata/threshold compatibility checks in `inference.py` | Final metadata and schema |
| Website | Redesigned the Streamlit theme and all seven pages (new Research Lab tabs for final evaluation, imbalance, threshold, subgroups; SHAP stability; local-vs-cloud performance labelling) | Three reference screenshots for mood only; no branding, statistics or text copied |
| Docs | Updated README, PROVENANCE, PAPER_HANDOFF and this log | n/a |

A backup of the pre-redesign application is on branch `backup/pre-redesign-2026-12-10`.

## Website usability redesign (12 December 2026, same tool)
| Area | What the AI did | Human inputs it relied on |
|---|---|---|
| Website | Regrouped the website into five sections; wrote the guided three-step assessment, the plain-language result, the home and About Us pages, the simplified architecture diagram and the style fixes. Model, data, metrics, API and benchmark code were not changed; predictions were compared with the previous version on 64 profiles | Redesign brief and approval by the team |
| Integration | Placed the redesign on top of the latest `main` as one commit. Commits up to `a149f10` made with the tool carry a `Co-Authored-By: Claude` trailer; this one does not, and this log is the record of AI assistance instead | Team instruction |

## What the AI did NOT do
- It did not retrain, tune or modify the ML model. The exported `.joblib` is used byte-for-byte (SHA-256 logged).
- It did not invent results. Every value shown in the app comes from model files, CSV exports or measured telemetry.
- It did not write the IEEE paper or the slides.

## Responsibilities that remain with the team
- Review and understand every module before the defence (the course requires that each member can explain every line).
- Align the research-question wording in `app/views/about.py` with the approved proposal.
- Set the real GitHub URL (`SLEEPSENSE_GITHUB_URL` environment variable or `src/sleepsense/config.py`).
- Verify `dataset_summary.csv` (the only remaining transcribed table) against the notebook.
- Resolve the `target_mapping_verified: false` flag in `models/model_metadata.json` (see `data/research/PROVENANCE.md`).
- Make the Git commits under each member's own account (commit history is assessed).

Suggested declaration sentence: *"Generative AI (Claude, Anthropic) assisted in drafting the application code, tests,
benchmark scripts and technical documentation under the supervision of A. Hamidova. All code was reviewed and
executed by the team. All reported measurements were produced by running the code. The ML model was developed by the team
without AI modification."* Adjust the wording to what actually happened.
