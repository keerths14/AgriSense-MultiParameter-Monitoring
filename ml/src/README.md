
# Machine Learning Source Code

This directory contains the Python scripts developed for the AgriSense rice yield prediction and evaluation pipeline.

## Project Workflow

The source files cover the following stages:

1. **Dataset Integrity Audit** – Examines dataset quality and integrity.
2. **Weather Data Integration** – Merges NASA daily weather data.
3. **Progressive Weather Dataset Construction** – Builds datasets with varying levels of seasonal weather availability.
4. **Yield Prediction** – Evaluates machine learning models under different weather availability scenarios.
5. **Model Tuning and Error Analysis** – Performs model tuning and prediction error analysis.
6. **Temporal Model Comparison** – Compares model performance using temporal evaluation.
7. **Edge Inference** – Supports rice yield prediction using a trained model on Raspberry Pi.

## Models

- Random Forest
- Gradient Boosting
- Ridge Regression

## Execution Environment

- Python
- NumPy
- Pandas
- Scikit-learn
- Joblib

Refer to the project-level README for setup instructions and implementation details.

## Notes

Dataset files and trained model artifacts are maintained separately from the source scripts. File paths and dependencies may need to be configured before execution.
