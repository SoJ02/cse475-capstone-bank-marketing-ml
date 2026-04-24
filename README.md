# Customer Conversion Prediction Pipeline

This project predicts whether a banking customer will subscribe to a term deposit, using end-to-end machine learning workflows from EDA to model comparison and deployment planning.

## Business problem

Marketing teams need to prioritize outreach toward customers most likely to convert. This project frames the problem as binary classification and benchmarks multiple models for ranking and decision support.

## Project scope

- Data exploration and feature understanding
- Preprocessing and modeling
- Multi-model evaluation
- Deployment-oriented analysis and model governance considerations

## Tech stack

- Python
- pandas, NumPy, scikit-learn
- XGBoost
- Jupyter

## How to run

1. Create and activate a Python virtual environment.
2. Install dependencies.
3. Open notebooks and run top-to-bottom.

```bash
python -m venv venv
venv\Scripts\activate
pip install pandas numpy scikit-learn xgboost matplotlib seaborn shap jupyter
jupyter lab
```

Use `bank_marketing.csv` in the repository root as the input dataset.

## Results

Model comparison in notebooks shows strong ranking performance:

- Logistic Regression AUC: `0.8641`
- Random Forest AUC: `0.9158`
- XGBoost AUC: `0.9238` (best among tested models)

The pipeline demonstrates that boosted tree methods provide the strongest lift for this dataset, while maintaining interpretable feature signals.

## Repository contents

- EDA notebook
- Modeling notebook
- Deployment/operational notebook
- Dataset and serialized model artifacts (`.pkl`)
