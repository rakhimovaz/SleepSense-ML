# Open items before submission (paper)
- C1 Compile on Overleaf (upload paper/SleepSense_Paper_Overleaf.zip), fix any warnings, check 6-8 pages. Not compiled locally (no LaTeX installed).
- C2 Write Discussion, Conclusion and the Related-Work synthesis yourselves (yellow AUTHOR boxes), then set \shownotesfalse.
- R1 Verify every reference marked ADDED in references.bib (DOI resolves). Ref [2] Morimoto 2026 has no DOI.
- E1 Cloud performance: no raw cloud telemetry is in results/. Run the Performance Lab on sleepsense.streamlit.app, download the CSV, commit it, then report it separately from the local run.
- D1 RQs: the paper keeps the approved RQ1-RQ3; align the app's About page to them.
- D2 Metadata flag target_mapping_verified=false vs notebook step 31 (verified). Re-export.
- D3 Test set was used in early notebook exploration: kept as a stated threat to validity.
- D4 Only LR was tuned; RF/XGBoost fixed settings. Stated in Methodology.
- D5 Ethics approval/exemption statement; team roles; AI statement wording.
