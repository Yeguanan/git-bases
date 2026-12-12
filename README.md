# Esophageal early mortality prediction using SEER

Development and Internal Validation of Machine Learning Models for Early Mortality Following Esophageal Cancer Diagnosis in the SEER Program

Research code for 30-day and 60-day mortality prediction. Eligible diagnoses from 2004–2022 are split by outcome into 70% training and 30% held-out validation, separately for each endpoint. This is random internal validation, not temporal or external validation.

## Final model and calculator

The models folder contains the fitted logistic pipelines, full JSON specifications (intercepts, coefficients, category levels, spline bases, preprocessing and recalibration), and endpoint-specific recalibration parameters.

Install dependencies with `pip install -r requirements_analysis.txt`.

Run `python predict_risk.py --input patients.csv --horizon 30 --output risks.csv` (use 60 for the other endpoint). Required fields and category levels are listed in the JSON specifications. The input must use the exact encoded clinical labels specified there, not unprocessed SEER codes. The calculator is for research validation only.

The final probability is expit(a + b * logit(p)), where p is the fitted logistic pipeline probability clipped to [1e-6, 1-1e-6]. Recalibration uses training out-of-fold predictions. Only logistic regression was recalibrated. No algorithmic superiority or clinical readiness is established.

## Reproduce analysis

Obtain authorized access to the relevant SEER data independently. Place the original CSV one directory above this repository, with the filename specified by SOURCE in reanalyze.py, or edit SOURCE to its location. The export must contain the column names documented in reanalyze.py and harmonize_fields.py.

Run in order:

1. `python prepare_dataset.py`
2. `python reanalyze.py`
3. `python summarize_results.py`
4. `python extra_sensitivity.py`
5. `python audit_and_refresh_statistics.py`
6. `python restyle_figures.py`

No patient-level data, patient predictions, manuscript files, credentials, or local logs are included. Original SEER access conditions continue to apply. The export session was not retained; its original settings cannot be independently reconstructed. Some neural-network fits reached the iteration limit. No independent external validation was performed.

## Data resource

SEER November 2025 data documentation: https://seer.cancer.gov/data-software/documentation/seerstat/nov2025/

## Environment

Python 3.12.14; recorded package versions are in requirements_analysis.txt. These record the analysis environment and may require an equivalent compatible environment if exact versions are unavailable. Saved model compatibility must be checked when changing versions.
