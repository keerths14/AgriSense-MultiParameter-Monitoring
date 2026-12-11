
# Trained Model Artifacts

This directory contains serialized machine learning models used in the AgriSense rice yield prediction pipeline.

## Selected Model

**Weather_25pct_RandomForest.joblib**

- Algorithm: Random Forest Regression
- Weather availability: 25% of the seasonal window
- Training period: 1997–2016
- Evaluation period: 2017–2022
- Test MAE: 0.4812 t/ha
- Test RMSE: 0.6334 t/ha
- Test R²: 0.1104

The serialized model supports offline rice yield inference on Raspberry Pi.

See the main ML README for methodology and evaluation details.
