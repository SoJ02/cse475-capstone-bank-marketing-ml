# Customer Conversion Prediction Pipeline

This project builds a production-style ML workflow to predict whether a customer is likely to subscribe to a term-deposit offer.

The repository covers the full lifecycle:

- exploratory analysis and feature understanding,
- model training and comparison,
- ranking-focused evaluation for decision support,
- deployment and model-governance considerations.

## Business Context

In outbound campaigns, teams want to prioritize contacts with highest expected conversion probability.  
A robust classifier helps:

- increase conversion rate for fixed campaign budgets,
- reduce low-yield outreach,
- support explainable targeting decisions.

## Problem Framing

- **Task type:** Binary classification
- **Target:** conversion / non-conversion
- **Data type:** tabular customer and campaign features
- **Evaluation emphasis:** discrimination quality and ranking utility (AUC + class metrics)

## Pipeline Scope

### 1) EDA and Data Quality

- class distribution checks,
- missing-value and outlier profiling,
- feature distribution analysis,
- early signal identification.

### 2) Preprocessing

- encoding for categorical features,
- scaling for model families that require standardized input,
- train/test split with reproducible setup.

### 3) Model Benchmarking

Models evaluated include:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- additional baseline learners for comparison

### 4) Evaluation

Metrics captured in notebooks include:

- Accuracy
- Precision / Recall / F1
- ROC AUC
- confusion-matrix driven error analysis

### 5) Deployment Readiness

- serialized artifacts (`.pkl`) for model/scalers/encoders,
- deployment-focused notebook workflow,
- notes on reliability and responsible usage.

## Environment Setup

```bash
python -m venv venv
venv\Scripts\activate
pip install pandas numpy scikit-learn xgboost matplotlib seaborn shap jupyter
jupyter lab
```

## How to Run

1. Ensure `bank_marketing.csv` is present in repository root.
2. Open notebooks in this order:
   - `customer-conversion-eda.ipynb`
   - `customer-conversion-modeling.ipynb` (or `customer-conversion-modeling-v2.ipynb`)
   - `customer-conversion-deployment.ipynb`
3. Run notebooks top-to-bottom for reproducible outputs.

## Results Snapshot

Observed AUC values from notebook experiments:

- Logistic Regression: `0.8641`
- Random Forest: `0.9158`
- XGBoost: `0.9238` (best in current benchmark set)

Interpretation:

- ensemble/boosted trees outperform linear baseline on this feature space,
- the best model provides strong ranking capability for conversion prioritization.

## Repository Contents

- `customer-conversion-eda.ipynb` - exploratory and diagnostic analysis
- `customer-conversion-modeling.ipynb` - main modeling benchmark
- `customer-conversion-modeling-v2.ipynb` - alternate modeling run
- `customer-conversion-deployment.ipynb` - deployment + governance workflow
- `bank_marketing.csv` - input dataset
- `*.pkl` artifacts - trained components for reuse

## Limitations and Next Steps

- evaluate calibration quality for probability-driven business thresholds,
- add threshold optimization tied to campaign economics,
- implement automated retraining and drift monitoring,
- package as API service for direct CRM integration.
