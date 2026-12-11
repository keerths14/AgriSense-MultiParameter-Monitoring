
# Trained Model Artifacts

This directory contains the serialized machine learning model used in the AgriSense rice yield prediction pipeline.

## 1. Selected Model

**Weather_25pct_RandomForest.joblib**

| Attribute | Details |
|---|---|
| Model | Random Forest Regressor |
| Feature configuration | 25% seasonal weather availability |
| Training period | 1997–2016 |
| Testing period | 2017–2022 |
| Serialization format | Joblib |
| Deployment target | Raspberry Pi |

## 2. Model Evaluation

The selected model was evaluated on an independent chronological test dataset.

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.4812 t/ha |
| Root Mean Squared Error (RMSE) | 0.6334 t/ha |
| R² Score | 0.1104 |

The model achieved a 28.11% reduction in MAE compared with the global training mean baseline.

Previous-year persistence achieved a comparable test MAE of 0.4781 t/ha. This highlights the importance of evaluating the model against historical baselines.

## 3. Model Deployment

The serialized model supports offline rice yield inference on Raspberry Pi.

The inference implementation is available in:

[`../src/13_pi_yield_inference.py`](../src/13_pi_yield_inference.py)

A representative offline inference demonstration produced a rice yield estimate of 3.889 t/ha.

## 4. Loading the Model

The model can be loaded using Joblib:

```python
import joblib

model = joblib.load("Weather_25pct_RandomForest.joblib")
```

The input features must follow the same preprocessing and feature ordering used during model training.

## 5. Reproducibility Notes

For reproducible inference:

- Use the compatible Python and scikit-learn environment.
- Maintain the original feature ordering.
- Apply the same preprocessing used during training.
- Ensure all required model dependencies are installed.

Only load serialized model files from trusted sources.

## 6. Related Resources

- [Machine Learning Pipeline](../README.md)
- [Source Code](../src/README.md)
- [Evaluation Figures](../figures/)
- [Raspberry Pi Implementation](../../raspberry_pi/)

## Model Artifact Availability

The trained model exceeds GitHub's standard browser upload limit.

The model artifact is retained separately and will be linked here when hosted.

**Model:** `Weather_25pct_RandomForest.joblib`

**Format:** Joblib
## Publication

This model supports the rice yield prediction work accepted at IConSCEPT 2026.

**An Embedded Multi-Parameter Soil and Micro-Climate Monitoring Platform with Edge Analytics and Data-Driven Rice Yield Prediction.**
