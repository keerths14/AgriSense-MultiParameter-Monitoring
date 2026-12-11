"""
AgriSense AI inference API + dashboard host for Raspberry Pi.

This service is intentionally separate from the existing sensor gateway:
- Existing sensor gateway remains on port 5000.
- This AI/dashboard service runs on port 5001.
- Dashboard is served from this same service.
- Sensor readings are fetched by the browser from port 5000.

Run from this directory using the AI virtual environment:
    python app.py
"""
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "rice_yield_rf.joblib"
FEATURE_COLUMNS = [
    "district",
    "season",
    "area",
    "nitrogen",
    "phosphorus",
    "potassium",
    "ph",
]

# Serve the dashboard assets from this folder.
app = Flask(__name__, static_folder=None)
CORS(app)
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}. "
                "Keep rice_yield_rf.joblib in the models folder."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def make_features(payload):
    if not isinstance(payload, dict):
        raise ValueError("JSON object expected.")
    missing = [column for column in FEATURE_COLUMNS if column not in payload]
    if missing:
        raise ValueError("Missing model inputs: " + ", ".join(missing))

    row = {}
    for column in FEATURE_COLUMNS:
        value = payload[column]
        if column in ("district", "season"):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{column} must be a non-empty string.")
            row[column] = value.strip()
        else:
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{column} must be numeric.")
            if not pd.notna(number):
                raise ValueError(f"{column} must be a finite number.")
            row[column] = number

    return pd.DataFrame([[row[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)


@app.get("/")
def dashboard():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/<path:asset_path>")
def dashboard_assets(asset_path):
    # Only serve files within the dashboard package directory.
    return send_from_directory(BASE_DIR, asset_path)


@app.get("/api/health")
def health():
    try:
        model = get_model()
        return jsonify({
            "status": "ok",
            "service": "AgriSense AI API",
            "model": MODEL_PATH.name,
            "features": FEATURE_COLUMNS,
            "model_loaded": model is not None,
        })
    except Exception as exc:
        return jsonify({
            "status": "error",
            "service": "AgriSense AI API",
            "model_loaded": False,
            "error": str(exc),
        }), 503


@app.post("/api/predict")
def predict():
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Send a JSON object containing the seven model inputs."}), 400
        features = make_features(payload)
        prediction = float(get_model().predict(features)[0])
        return jsonify({
            "predicted_yield": prediction,
            "unit": "t/ha",
            "model": MODEL_PATH.name,
        })
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        app.logger.exception("AI prediction failed")
        return jsonify({"error": f"Model inference failed: {exc}"}), 500


if __name__ == "__main__":
    print("AgriSense dashboard + AI API: http://0.0.0.0:5001")
    print(f"Model file: {MODEL_PATH}")
    print("Sensor gateway expected at port 5000.")
    app.run(host="0.0.0.0", port=5001, debug=False)
