
# Rice Yield Prediction and Machine Learning Pipeline

This directory contains the historical data processing, machine learning, evaluation, and edge inference components of the AgriSense multi-parameter soil and micro-climate monitoring platform.

The work is part of:

**An Embedded Multi-Parameter Soil and Micro-Climate Monitoring Platform with Edge Analytics and Data-Driven Rice Yield Prediction**

Accepted at **IConSCEPT 2026**.

## 1. Overview

The machine learning component investigates district-level rice yield prediction in Tamil Nadu using historical agricultural statistics and seasonal weather data.

The pipeline evaluates how different levels of seasonal weather availability influence prediction performance and validates the models using a strict chronological train-test split.

The ML pipeline operates independently of the real-time ESP32 sensor acquisition subsystem. It uses historical district-level agricultural and weather datasets rather than live sensor measurements.

## 2. Dataset

The historical dataset was constructed using:

- Tamil Nadu district-level crop production statistics.
- NASA POWER historical weather data.
- District, season, and cultivated area information.

| Attribute | Description |
|---|---|
| Total observations | 1,166 |
| Geographic coverage | 37 districts |
| Period | 1997–2022 |
| Crop | Rice |
| Seasons | Kharif, Winter, Summer, Autumn, Whole Year |
| Training period | 1997–2016 |
| Testing period | 2017–2022 |

The production column was excluded from the features to prevent algebraic leakage because yield is calculated as production divided by cultivated area.

## 3. Machine Learning Methodology

Three regression algorithms were evaluated:

- Random Forest Regression
- Gradient Boosting Regression
- Ridge Regression

Five feature configurations were considered:

1. Agriculture-only baseline
2. 25% seasonal weather availability
3. 50% seasonal weather availability
4. 75% seasonal weather availability
5. 100% seasonal weather availability

Nine NASA POWER weather variables were incorporated into the progressive seasonal configurations.

### Model Evaluation

A chronological split was used to prevent temporal data leakage:

- Training and cross-validation: 1997–2016
- Independent testing: 2017–2022

Hyperparameter tuning was performed using five-fold expanding-window TimeSeriesSplit cross-validation, optimizing Mean Absolute Error (MAE).

The models were also compared against four historical baselines:

- Global training mean
- Per-district training mean
- Per-district linear trend
- Previous-year persistence

## 4. Key Results

The Weather-25%-Random-Forest configuration achieved the following results on the held-out test set:

| Metric | Result |
|---|---:|
| MAE | 0.4812 t/ha |
| RMSE | 0.6334 t/ha |
| R² | 0.1104 |
| 5-fold CV MAE | 0.7627 ± 0.1791 t/ha |

The model reduced MAE by 28.11% compared with the global training mean baseline.

However, its test MAE was closely matched by previous-year persistence (0.4781 t/ha). The relatively low R² and observed prediction variance compression highlight the limitations of district-level historical features and the absence of farm-level management variables.

### Evaluation Figures

**Observed vs. Predicted Rice Yield**

![Observed vs Predicted Rice Yield](figures/observed_vs_predicted_weather25_rf.png)

**Prediction Error Under Progressive Weather Availability**

![Progressive Weather Availability](figures/weather_availability.png)

## 5. Raspberry Pi Edge Inference

The selected Weather-25%-Random-Forest model was serialized and executed locally on a Raspberry Pi.

The offline inference demonstration produced a representative rice yield estimate of **3.889 t/ha**, without requiring cloud connectivity.

The serialized model artifact and inference scripts are part of the edge deployment workflow.

## 6. Source Code

The `src/` directory contains scripts for:

- Dataset integrity auditing
- NASA POWER weather data integration
- Progressive weather dataset construction
- Model training and evaluation
- Ridge regression tuning and error analysis
- Temporal model comparison
- Raspberry Pi yield inference

Refer to [`src/README.md`](src/README.md) for source-code organization.

## 7. Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Joblib
- NASA POWER API
- Raspberry Pi

## 8. Limitations and Future Work

The current work has several limitations:

- The sensing prototype and historical yield prediction pipeline are structurally independent.
- Sensor measurements and derived indicators are laboratory proof-of-concept outputs, not calibrated agronomic measurements.
- The prediction model does not incorporate farm-level management variables such as irrigation and fertilizer application.
- District-level predictions exhibit temporal and spatial variability.
- The relatively low R² indicates substantial unexplained yield variation.

Future work includes calibrated multi-season field experiments, expanded spatial datasets, integration of crop-management variables, and bridging the real-time sensing and historical prediction subsystems.

## Publication

**Keerthana R B et al.**

"An Embedded Multi-Parameter Soil and Micro-Climate Monitoring Platform with Edge Analytics and Data-Driven Rice Yield Prediction."

2026 International Conference on Signal Processing, Computation, Electronics, Power and Telecommunication (IConSCEPT).

