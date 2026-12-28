# ICU Patient Survival Prediction

End-to-end machine learning pipeline for ICU mortality risk assessment across **91,713 encounters** (230+ raw clinical features, ~8.6% mortality / 91.3% survival), built with leak-free preprocessing, domain feature engineering, two-stage feature selection, threshold-tuned XGBoost, 5-fold stratified cross-validation, and a Streamlit deployment GUI.

## Team
* Mohamed Ahmed Abd-Elkreem
* Moamen Mohmed
* Ahmed Sheref
* Verena Shaker[cite: 53]

## Pipeline & Key Findings
* **EDA & Redundancy Checks:** Confirmed severe class imbalance (83,798 survived vs. 7,915 died), identified sparse hour-1 lab columns (80–92% missing), observed a ~4–5x mortality rise across age bins, checked 2D PCA overlap (~14.7% variance explained by PC1+PC2), and flagged near-duplicate features such as `d1_sysbp_min` and `d1_sysbp_noninvasive_min` (r = 0.99) plus APACHE probability correlation (r = 0.88).
* **Data Cleaning:** Dropped 74 columns with >50% missingness, imputed remaining numeric/categorical columns (median/most-frequent), and one-hot encoded categoricals to 156 features.
* **Feature Engineering:** Added clinical risk flags (hypotension, tachycardia, hypoxia), `shock_index`, `gcs_total_score`, `spo2_resprate_ratio`, day-1 vital ranges (max − min), and log transforms for skewed labs (e.g., BUN, creatinine).
* **Imbalance Experiments:** Tested SMOTE on the training split first (39% recall on "Died" at 0.50 threshold, missing 61% of deaths; AUROC 0.888, AUPRC 0.540), then pivoted to XGBoost's native `scale_pos_weight` to avoid synthetic vitals and preserve probability calibration.
* **Two-Stage Feature Selection:** Reduced 156 encoded features to 80 via Mutual Information and pruned to 40 features via Recursive Feature Elimination (RFE) on a leakage-safe 80/20 split.
* **Model Selection:** Selected **XGBoost** (AUROC `0.893`, AUPRC `0.554`) over comparative baselines.
* **Threshold Tuning:** Moved from default `0.50` (Precision `0.31`, Recall `0.77`, F1 `0.44`) to **`0.40`** (Recall `0.84`, Precision `0.26`; approximate test confusion matrix: 12,915 TN, 3,845 FP, 256 FN, 1,327 TP out of 1,583 actual deaths).
* **Stability & Debugging:** 5-fold stratified CV showed low variance (AUROC ±0.0012, AUPRC ±0.0056); also caught and fixed a stray-cell pipeline reset bug (`KeyError`).[cite: 53]

## Saved Artifacts & Streamlit GUI
* **Artifacts:** `xgb_icu_model.pkl`, `num_imputer.pkl`, `cat_imputer.pkl`, `final_40_features.json`, `chosen_threshold.json`, `encoded_columns.json`.
* **GUI Flow:** Accepts ~24 raw clinical inputs, fills unlisted fields with training-set medians, recomputes engineered features, selects the exact 40 columns, runs XGBoost inference, and applies the `0.40` cutoff with a decision-support disclaimer.[cite: 53]

## Limitations & Next Steps
* **Caveats:** Feature selection ran once on the original split (not nested inside CV), single-hospital-system (WiDS-style) data lacks external validation, `0.40` is one trade-off, and GUI validation has not yet covered real clinician workflows.
* **Future Work:** SHAP explainability, nested cross-validation, external multi-hospital validation, and calibration analysis (Brier score and calibration curves).[cite: 53]

## Setup & Usage
```bash
python -m pip install -r requirements.txt
streamlit run app.py
