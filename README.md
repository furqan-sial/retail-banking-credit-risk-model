# Retail & Banking Credit Risk Model

End-to-end credit risk segmentation and statistical scorecard built on a 5,000-applicant banking loan dataset using **SQL CTEs**, **Weight of Evidence (WoE) / Information Value (IV)**, and **Logistic Regression** mapped to a **300–850 credit score**.

## Live Interactive Scorecard
Once GitHub Pages is enabled, view the interactive underwriting report at `dashboard/index.html` (featuring an interactive score cutoff simulator, IV feature filtering, and scorecard band calibration).

## Repository Structure

- `data/loans_raw.csv` — Synthetic retail/commercial loan dataset (5,015 raw rows including duplicates, missing values, and outliers; 5,000 unique applicants)
- `sql/02_risk_segmentation_ctes.sql` — Multi-CTE SQL pipeline for deduplication, outlier/null hygiene, financial ratios, and risk tiering
- `src/credit_risk_model.py` — Python script computing WoE/IV feature rankings, train/test Logistic Regression, ROC-AUC/Gini, and 300–850 score bands
- `src/retail_banking_credit_risk_model.ipynb` — Interactive notebook with full execution output
- `dashboard/index.html` — Self-contained interactive underwriting report

## Key Findings

### 1. SQL Risk Tier Segmentation
| Risk Tier | Applicants | Portfolio Share | Avg DTI | Avg Credit Util | Avg 12m Delinq | Default Rate |
|---|---:|---:|---:|---:|---:|---:|
| Subprime | 1,332 | 26.64% | 0.381 | 0.506 | 1.53 | **25.83%** |
| High Risk | 1,965 | 39.30% | 0.344 | 0.397 | 0.37 | **13.13%** |
| Prime | 461 | 9.22% | 0.132 | 0.202 | 0.00 | **8.46%** |
| Near-Prime | 1,242 | 24.84% | 0.229 | 0.343 | 0.00 | **7.81%** |

### 2. Feature Screening (Information Value) & Model Performance
- **Strongest predictor:** `clean_delinq` (`IV = 0.3309`, Strong), followed by `clean_months` (`IV = 0.1003`, Medium).
- **Holdout discrimination:** **Test ROC-AUC = 0.7341** (`Gini = 0.4682`) on a stratified 80/20 split.

### 3. 300–850 Scorecard Calibration
| Score Band | Applicants | Avg Score | Predicted PD | Actual Default Rate |
|---|---:|---:|---:|---:|
| Poor (300-579) | 376 | 519.7 | 45.97% | **47.07%** |
| Fair (580-669) | 820 | 635.4 | 23.63% | **21.71%** |
| Good (670-739) | 2,295 | 710.3 | 12.23% | **12.94%** |
| Excellent (740-850) | 1,509 | 758.9 | 6.34% | **5.70%** |