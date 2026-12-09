# Provenance of research numbers

All numbers shown in the Research Lab and Explainable AI pages come from these files.
Nothing is re-computed from the dataset inside the app (the raw dataset is not shipped).

| File | Origin |
|---|---|
| model_comparison.csv | Exported by notebook step 30.1 (held-out test set, n = 9,897) |
| cross_validation.csv | Exported by notebook step 30.1 (5-fold stratified CV on training set) |
| cross_validation_folds.csv | Exported by notebook step 30.1 |
| diagnostic_experiment.csv | Exported by notebook step 30.1 (class-weight ablation) |
| shap_importance.csv | Exported by notebook step 30.1 (mean abs. SHAP, LinearExplainer, 500 test rows, background 500 train rows subsampled to 100 by SHAP) |
| confusion_matrices.csv | Transcribed from printed notebook output (LR, RF); Baseline and XGBoost derived arithmetically, see `Source` column |
| feature_selection.csv | Transcribed from notebook step 32.1 output (rounded to 4 d.p. in the notebook) |
| preprocessing_comparison.csv | Transcribed from notebook step 33 output (rounded to 4 d.p.) |
| bootstrap_ci.csv | Transcribed from notebook step 34.2 output (1,000 bootstrap resamples, rounded to 4 d.p.) |
| dataset_summary.csv | Transcribed from notebook outputs; cell numbers given per row |

Recommended for the ML owner: export the transcribed tables directly from the notebook
as CSV so that they are machine-generated, then replace these files.

Notebook: `SleepSense_ML_Experiments-3.ipynb` (cells numbered from 0 in file order).
Dataset: Hidaka T. et al. (2020), Dryad, https://doi.org/10.5061/dryad.31zcrjdjn
