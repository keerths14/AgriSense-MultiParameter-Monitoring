
# AgriSense – Multi-Parameter Soil & Micro-Climate Monitoring

An IoT-based agricultural monitoring platform combining multi-parameter soil and environmental sensing, Raspberry Pi edge analytics, and machine-learning-based rice yield prediction.

Developed as an Open Lab project, AgriSense explores how embedded systems, environmental sensing, edge computing, and data-driven modelling can support agricultural monitoring and decision-making.

---

## Project Overview

AgriSense is designed around two complementary subsystems:

**1. Real-Time Monitoring and Edge Analytics**

An ESP32-based sensor node acquires soil and environmental parameters. Sensor readings are transmitted to a Raspberry Pi for local processing, data logging, and visualization.

**2. Historical Rice Yield Prediction**

A machine learning pipeline uses historical agricultural statistics and NASA POWER weather data to investigate district-level rice yield prediction in Tamil Nadu.

The historical ML pipeline is evaluated independently of the real-time sensor acquisition subsystem.

---

## System Architecture

```text
             REAL-TIME MONITORING
                     |
                     v
             ESP32 Sensor Node
                     |
       +-------------+-------------+
       |             |             |
       v             v             v
  Soil Sensors   Temperature   Environmental
                 & Humidity      Sensors
       |             |             |
       +-------------+-------------+
                     |
                     v
             Serial Communication
                     |
                     v
              Raspberry Pi 4
                     |
          +----------+----------+
          |          |          |
          v          v          v
       Data       Edge       Dashboard
      Logging   Processing   & Display


          HISTORICAL ML PIPELINE
                     |
          +----------+----------+
          |                     |
          v                     v
  Agricultural Statistics   NASA POWER
          |                Weather Data
          +----------+----------+
                     |
                     v
             Dataset Processing
                     |
                     v
           Machine Learning Models
                     |
                     v
          Rice Yield Prediction
                     |
                     v
           Raspberry Pi Inference
```

---

## 1. Hardware and Sensor Acquisition

The ESP32 serves as the integrated sensor acquisition node.

### Sensors and Parameters

| Sensor | Measured Parameter |
|---|---|
| Soil Moisture Sensor | Soil moisture |
| pH Sensor | Soil pH |
| DS18B20 | Soil temperature |
| DHT11 | Ambient temperature and humidity |
| BMP280 | Air temperature and atmospheric pressure |
| BH1750 | Light intensity |
| LM35 | Additional temperature measurement |

### Hardware Platform

- ESP32 development board
- Raspberry Pi 4 Model B
- Soil and environmental sensors

### Communication

The ESP32 transmits structured sensor readings over serial communication for Raspberry Pi-side processing.

The machine-readable output includes sensor values, timestamps, and measurements required for subsequent processing.

**Source code:** [`hardware/esp32/`](hardware/esp32/)

---

## 2. Raspberry Pi Edge Processing

The Raspberry Pi 4 acts as the local edge-processing platform.

The Raspberry Pi application provides:

- Sensor data handling
- Local application and dashboard services
- Data visualization
- Integration with the yield prediction interface

### Software Stack

- Python
- Flask
- HTML
- CSS
- JavaScript

### Application Files

| File | Description |
|---|---|
| `app.py` | Flask application and prediction interface |
| `index.html` | Dashboard interface |
| `style.css` | Dashboard styling |
| `script.js` | Client-side functionality |
| `requirements.txt` | Python dependencies |

**Source code:** [`raspberry_pi/`](raspberry_pi/)

---

## 3. Machine Learning – Rice Yield Prediction

The machine learning component investigates district-level rice yield prediction in Tamil Nadu using historical agricultural statistics and seasonal weather data.

### Dataset

| Attribute | Details |
|---|---|
| Observations | 1,166 |
| Geographic coverage | 37 districts |
| Historical period | 1997–2022 |
| Crop | Rice |
| Training period | 1997–2016 |
| Testing period | 2017–2022 |

The dataset combines historical agricultural statistics with NASA POWER weather information.

### Machine Learning Models

Three regression algorithms were evaluated:

- Random Forest Regression
- Gradient Boosting Regression
- Ridge Regression

### Progressive Weather Availability

The experiments investigate five feature configurations:

1. Agriculture-only baseline
2. 25% seasonal weather availability
3. 50% seasonal weather availability
4. 75% seasonal weather availability
5. 100% seasonal weather availability

A chronological train-test split and expanding-window time-series cross-validation were used for model evaluation.

### Selected Model Results

The Weather-25%-Random-Forest configuration achieved:

| Evaluation Metric | Result |
|---|---:|
| MAE | 0.4812 t/ha |
| RMSE | 0.6334 t/ha |
| R² | 0.1104 |

The model reduced MAE by 28.11% compared with the global training mean baseline.

Previous-year persistence achieved a comparable MAE of 0.4781 t/ha, highlighting the importance of historical baseline comparisons.

### Evaluation Visualizations

**Observed vs. Predicted Rice Yield**

![Observed vs Predicted Rice Yield](ml/figures/observed_vs_predicted_weather25_rf.png)

**Yield Prediction Error Under Progressive Weather Availability**

![Progressive Weather Availability](ml/figures/weather_availability.png)

### Edge Inference

The selected trained model was serialized and demonstrated for offline inference on Raspberry Pi.

A representative inference produced a rice yield estimate of **3.889 t/ha**.

**Source code:** [`ml/src/`](ml/src/)

**Model documentation:** [`ml/models/`](ml/models/)

---

## 4. Repository Structure

```text
AgriSense-MultiParameter-Monitoring/
│
├── hardware/
│   └── esp32/
│       └── esp32_sensor_node.ino
│
├── raspberry_pi/
│   ├── app.py
│   ├── index.html
│   ├── style.css
│   ├── script.js
│   ├── requirements.txt
│   └── README.md
│
├── ml/
│   ├── README.md
│   │
│   ├── figures/
│   │   ├── observed_vs_predicted_weather25_rf.png
│   │   └── weather_availability.png
│   │
│   ├── src/
│   │   ├── agrisense_dataset_integrity_audit.py
│   │   ├── 08_merge_nasa_daily.py
│   │   ├── 09_build_progressive_weather_dataset.py
│   │   ├── 10_progressive_weather_prediction.py
│   │   ├── 11_tune_ridge_and_error_analysis.py
│   │   ├── 12_temporal_model_comparison.py
│   │   ├── 13_pi_yield_inference.py
│   │   └── README.md
│   │
│   └── models/
│       └── README.md
│
├── .gitignore
└── README.md
```

The trained model artifact is maintained separately because it exceeds GitHub's standard browser upload limit. Its hosting link will be added to the model documentation when available.

---

## 5. Technology Stack

| Category | Technologies |
|---|---|
| Embedded Systems | ESP32 |
| Edge Computing | Raspberry Pi 4 |
| Sensor Interfacing | I2C, OneWire, ADC, UART |
| Programming | Python, C++ |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Data Processing | NumPy, Pandas |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Data Visualization | Matplotlib |
| Weather Data | NASA POWER |

---

## 6. Current Limitations and Future Work

- Calibrated multi-season field validation of soil and micro-climate measurements.
- Improved sensor reliability and long-term data acquisition.
- Integration of real-time sensor-derived indicators with agricultural datasets.
- Incorporation of additional crop-management and agronomic variables into yield prediction.
- Further evaluation of spatial and temporal model generalization.
- Improved offline inference and deployment workflows.

---

## 7. Research Publication

**An Embedded Multi-Parameter Soil and Micro-Climate Monitoring Platform with Edge Analytics and Data-Driven Rice Yield Prediction**

Accepted at:

**2026 International Conference on Signal Processing, Computation, Electronics, Power and Telecommunication (IConSCEPT 2026).**

---

## 8. Contributors

Developed as a collaborative undergraduate research and engineering project.

---

## Acknowledgements

We acknowledge the academic guidance and institutional support provided during the development of this project.
