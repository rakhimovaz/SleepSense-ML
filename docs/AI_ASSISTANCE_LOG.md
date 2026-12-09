# Generative-AI assistance log (for the academic-integrity declaration)

**Tool:** Claude (Anthropic), used through the Claude Code desktop app. **Date:** 10 December 2026.
**Requested by:** Aziza Hamidova (web application, integration, testing and engineering).

## What the AI assistant did
| Area | AI contribution | Human inputs it relied on |
|---|---|---|
| Inspection | Read the team's notebook, exported model, metadata, result CSVs and the course guideline/marking sheets | Files supplied by the team |
| Codebook check | Retrieved the category-code meanings from the public Dryad dataset page | Dataset DOI from the notebook |
| Application code | Drafted `src/sleepsense/*`, `app/*`, `benchmarks/run_all.py` | Team's trained model (unchanged), design brief |
| Tests | Drafted the pytest suite (88 tests) and ran it | n/a |
| Measurements | Ran the benchmark harness. All numbers in `results/` are real measurements produced by the code on the team laptop | n/a |
| Research tables | Transcribed printed notebook outputs into CSV (confusion matrices, feature-selection, scaling, bootstrap) and derived two confusion matrices arithmetically, documented in `data/research/PROVENANCE.md` | Notebook outputs by the ML team |
| Documentation | Drafted README, architecture/schema/environment docs, diagrams, demo guide, paper hand-off | n/a |

## What the AI did NOT do
- It did not retrain, tune or modify the ML model. The exported `.joblib` is used byte-for-byte (SHA-256 logged).
- It did not invent results. Every value shown in the app comes from model files, CSV exports or measured telemetry.
- It did not write the IEEE paper or the slides.

## Responsibilities that remain with the team
- Review and understand every module before the defence (the course requires that each member can explain every line).
- Align the research-question wording in `app/views/about.py` with the approved proposal.
- Set the real GitHub URL (`SLEEPSENSE_GITHUB_URL` environment variable or `src/sleepsense/config.py`).
- Verify the transcribed tables against the notebook, or ask the ML owner to export them as CSV directly.
- Make the Git commits under each member's own account (commit history is assessed).

Suggested declaration sentence: *"Generative AI (Claude, Anthropic) assisted in drafting the application code, tests,
benchmark scripts and technical documentation under the supervision of A. Hamidova. All code was reviewed and
executed by the team. All reported measurements were produced by running the code. The ML model was developed by the team
without AI modification."* Adjust the wording to what actually happened.
