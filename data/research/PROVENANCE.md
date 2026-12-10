# Provenance of research numbers

All numbers in the Research Lab, Explainable AI, Home and Demo pages come from the files below.
Nothing is re-computed from the dataset inside the app, and the raw dataset is not shipped.

**Source:** `SleepSense_FINAL_ML_Package.zip` (results/ folder) and `SleepSense_ML_Experiments-4.ipynb` by the ML team.
All CSV files except `dataset_summary.csv` are **machine-exported by the notebook** and copied unchanged.
The earlier hand-transcribed tables (`bootstrap_ci.csv`, `feature_selection.csv`, the `Source` column of the
confusion matrices) were removed when the final package arrived.

| File | Notebook step | Content |
|---|---|---|
| model_comparison.csv | 27.2 / 30.1 | Held-out test set (n = 9,897), all four models |
| cross_validation.csv, cross_validation_folds.csv | 27.1 / 30.1 | 5-fold stratified CV on the training set |
| diagnostic_experiment.csv | 26 | Logistic regression with vs without class weighting |
| confusion_matrices.csv | 30.1 | Test-set confusion matrices (the app shows "Majority Baseline" as "Baseline") |
| shap_importance.csv | 28.1 / 30.1 | Mean abs. SHAP per encoded column, LinearExplainer, 500 test rows, 500-row training background |
| feature_selection_comparison.csv | 32.1 | All features vs SelectPercentile(50%) |
| preprocessing_comparison.csv | 33 | With vs without StandardScaler |
| final_model_metrics.csv | 34.1 / 41.1 | Test metrics incl. specificity and balanced accuracy |
| bootstrap_confidence_intervals.csv | 34.2 | 1,000 bootstrap resamples of the test set, fixed model |
| gender_subgroup_analysis.csv | 36 | Test metrics by gender code |
| grouped_shap_importance.csv | 37 | Exact grouped SHAP: mean of abs. (sum of a variable's one-hot SHAP values) |
| shap_ranking_stability.csv, shap_stability_runs.csv | 38 | 100 bootstrap resamples of the 500 SHAP rows |
| threshold_optimization.csv | 39 | Threshold sweep on out-of-fold training predictions |
| smote_comparison.csv | 40.2 | Baseline vs class weighting vs SMOTENC (5-fold CV, mean and SD) |
| dataset_summary.csv | various | Transcribed from notebook output (counts, split, missing values) |
| figures/*.pdf | 35, 37, 39, 41.2, 41.3 | Original matplotlib exports. The PNGs are rasterised from these PDFs (PyMuPDF, 2.5x), except `final_confusion_matrix.png`, which came as PNG in the package |

## Model artifacts (`models/`)
- `sleepsense_model.joblib`: SHA-256 `d1ab1c535eaf3b2f1d5ea2d3c54db8487a0039e27e924c03426f5b91aea9074d`, byte-identical
  to the final package (step 42.3). Checked by `tests/test_final_package.py`.
- `model_metadata.json` (step 42.2): default threshold **0.50** (used by the app), experimental F1-optimal threshold
  0.49 (reported only, **not used**), target mapping `{"1": 0, "2": 1}`.
- `input_schema.json` (step 42.1): observed min/max/default per numeric feature and allowed category codes.

## Known inconsistency (for the ML owner)
Notebook step 31 states that the label mapping was checked against the Dryad documentation, but the exported
`model_metadata.json` still contains `"target_mapping_verified": false`. The app reports the flag as it is and does not
change it. If the mapping is confirmed, set the flag in the notebook and re-export the metadata.

Dataset: Hidaka T. et al. (2020), Dryad, https://doi.org/10.5061/dryad.31zcrjdjn
