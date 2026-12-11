"""
AgriSense - Raspberry Pi Yield Prediction Inference

Uses the validated Weather_25pct Random Forest model.

Model:
    Weather_25pct_RandomForest.joblib

Expected features:
    district
    season
    area
    temperature_mean_c_25pct
    temperature_max_c_25pct
    temperature_min_c_25pct
    humidity_mean_pct_25pct
    rainfall_total_mm_25pct
    rainfall_mean_mm_day_25pct
    solar_mean_mj_m2_day_25pct
    wind_mean_ms_25pct
    dew_point_mean_c_25pct

IMPORTANT:
This module performs inference only.
It does not retrain the model.
"""

from pathlib import Path
from datetime import datetime

import joblib
import pandas as pd


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = Path(
    "results/temporal_model_comparison/models/"
    "Weather_25pct_RandomForest.joblib"
)

OUTPUT_DIR = Path(
    "results/pi_inference"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# MODEL FEATURES
# ============================================================

FEATURES = [
    "district",
    "season",
    "area",

    "temperature_mean_c_25pct",
    "temperature_max_c_25pct",
    "temperature_min_c_25pct",

    "humidity_mean_pct_25pct",

    "rainfall_total_mm_25pct",
    "rainfall_mean_mm_day_25pct",

    "solar_mean_mj_m2_day_25pct",

    "wind_mean_ms_25pct",

    "dew_point_mean_c_25pct",
]


# ============================================================
# SAMPLE INPUT
# ============================================================

# This is ONLY a demonstration input.
#
# Replace these values with the actual structured inputs
# when integrating the system.

sample_input = {
    "district": "COIMBATORE",
    "season": "Summer",
    "area": 2.0,

    "temperature_mean_c_25pct": 28.5,
    "temperature_max_c_25pct": 34.2,
    "temperature_min_c_25pct": 23.7,

    "humidity_mean_pct_25pct": 72.0,

    "rainfall_total_mm_25pct": 185.0,
    "rainfall_mean_mm_day_25pct": 3.1,

    "solar_mean_mj_m2_day_25pct": 19.5,

    "wind_mean_ms_25pct": 2.4,

    "dew_point_mean_c_25pct": 22.5,
}


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("AGRISENSE - EDGE AI YIELD INFERENCE")
print("=" * 70)

print("\nLoading trained model...")

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )

model = joblib.load(
    MODEL_PATH
)

print(
    f"Model loaded successfully:\n"
    f"{MODEL_PATH}"
)


# ============================================================
# PREPARE INPUT
# ============================================================

input_df = pd.DataFrame(
    [sample_input]
)

missing_features = [
    feature
    for feature in FEATURES
    if feature not in input_df.columns
]

if missing_features:

    raise ValueError(
        "Missing model features:\n"
        + "\n".join(missing_features)
    )


input_df = input_df[
    FEATURES
]


# ============================================================
# PREDICTION
# ============================================================

print("\nInput:")
print(
    input_df.to_string(
        index=False
    )
)

prediction = model.predict(
    input_df
)[0]


# ============================================================
# OUTPUT
# ============================================================

timestamp = datetime.now().isoformat(
    timespec="seconds"
)

print("\n" + "-" * 70)

print(
    f"Predicted rice yield: "
    f"{prediction:.3f} t/ha"
)

print(
    f"Prediction timestamp: "
    f"{timestamp}"
)

print("-" * 70)


# ============================================================
# SAVE PREDICTION
# ============================================================

result = input_df.copy()

result[
    "predicted_yield_t_ha"
] = prediction

result[
    "prediction_timestamp"
] = timestamp

output_file = (
    OUTPUT_DIR
    / "yield_prediction.csv"
)

result.to_csv(
    output_file,
    index=False
)

print(
    f"\nPrediction saved to:\n"
    f"{output_file}"
)

print("\nInference complete.")