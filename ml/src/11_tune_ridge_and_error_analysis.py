"""
AgriSense - Ridge Tuning, Baseline Comparison and Error Analysis

Protocol
--------
Training : 1997-2016
Testing  : 2017-2022

IMPORTANT:
The 2017-2022 test set is never used for hyperparameter selection.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# PATHS
# ============================================================

INPUT = Path(
    "data/modelling/progressive/"
    "rice_yield_progressive_weather.csv"
)

OUTDIR = Path("results/ridge_final")
OUTDIR.mkdir(parents=True, exist_ok=True)

TARGET = "yield"


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 80)
print("AGRISENSE - RIDGE TUNING + BASELINE + ERROR ANALYSIS")
print("=" * 80)

print("\nLoading dataset...")
df = pd.read_csv(INPUT)

print(f"Rows loaded: {len(df):,}")


# ============================================================
# BASIC CLEANING
# ============================================================

df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["area"] = pd.to_numeric(df["area"], errors="coerce")
df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

df = df.dropna(subset=["year", TARGET]).copy()

df["year"] = df["year"].astype(int)

print(f"Rows after validation: {len(df):,}")


# ============================================================
# FIXED TEMPORAL SPLIT
# ============================================================

train = df[df["year"] <= 2016].copy()
test = df[df["year"] >= 2017].copy()

print("\n" + "-" * 80)
print("TEMPORAL SPLIT")
print("-" * 80)

print(f"Training rows : {len(train):,}")
print(f"Testing rows  : {len(test):,}")

print(
    f"Training years: "
    f"{train['year'].min()}-{train['year'].max()}"
)

print(
    f"Testing years : "
    f"{test['year'].min()}-{test['year'].max()}"
)


# ============================================================
# FEATURE SET
# ============================================================

features = [
    "district",
    "season",
    "area",
]

X_train = train[features].copy()
y_train = train[TARGET].copy()

X_test = test[features].copy()
y_test = test[TARGET].copy()


categorical_features = [
    "district",
    "season",
]

numerical_features = [
    "area",
]


# ============================================================
# PREPROCESSING
# ============================================================

numeric_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "scaler",
        StandardScaler()
    ),
])


categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )
    ),
])


preprocessor = ColumnTransformer([
    (
        "numeric",
        numeric_pipeline,
        numerical_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    ),
])


# ============================================================
# RIDGE PIPELINE
# ============================================================

pipeline = Pipeline([
    (
        "preprocessor",
        preprocessor
    ),
    (
        "model",
        Ridge()
    ),
])


# ============================================================
# TIME-ORDERED CROSS VALIDATION
# ============================================================

print("\n" + "-" * 80)
print("RIDGE HYPERPARAMETER TUNING")
print("-" * 80)

# The test period 2017-2022 remains completely untouched.
#
# Within 1997-2016, use expanding temporal folds.

tscv = TimeSeriesSplit(
    n_splits=5
)

alphas = [
    0.001,
    0.01,
    0.1,
    1,
    10,
    100,
    1000,
]

grid = GridSearchCV(
    estimator=pipeline,
    param_grid={
        "model__alpha": alphas
    },
    scoring="neg_mean_absolute_error",
    cv=tscv,
    n_jobs=-1,
    return_train_score=True,
)

grid.fit(X_train, y_train)


# ============================================================
# CV RESULTS
# ============================================================

cv_results = pd.DataFrame(grid.cv_results_)

cv_results["CV_MAE"] = (
    -cv_results["mean_test_score"]
)

cv_results["CV_MAE_std"] = (
    cv_results["std_test_score"]
)

cv_results = cv_results[
    [
        "param_model__alpha",
        "CV_MAE",
        "CV_MAE_std",
    ]
].sort_values("CV_MAE")

cv_results.to_csv(
    OUTDIR / "ridge_cv_results.csv",
    index=False
)

print("\nCross-validation results:")

print(
    cv_results.to_string(index=False)
)

best_alpha = grid.best_params_[
    "model__alpha"
]

print(
    f"\nSelected alpha: {best_alpha}"
)


# ============================================================
# FIT FINAL RIDGE
# ============================================================

final_model = grid.best_estimator_

final_model.fit(
    X_train,
    y_train
)

predictions = final_model.predict(
    X_test
)


# ============================================================
# METRICS FUNCTION
# ============================================================

def metrics(y_true, y_pred):

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    return mae, rmse, r2


ridge_mae, ridge_rmse, ridge_r2 = metrics(
    y_test,
    predictions
)


# ============================================================
# BASELINE
# ============================================================

# Baseline = mean yield of TRAINING PERIOD only.
#
# This is important:
# The test-period mean is NOT used.

train_mean = y_train.mean()

baseline_predictions = np.full(
    len(y_test),
    train_mean
)

baseline_mae, baseline_rmse, baseline_r2 = metrics(
    y_test,
    baseline_predictions
)


# ============================================================
# FINAL MODEL COMPARISON
# ============================================================

comparison = pd.DataFrame([
    {
        "model": "Training_mean_baseline",
        "MAE_t_ha": baseline_mae,
        "RMSE_t_ha": baseline_rmse,
        "R2": baseline_r2,
    },
    {
        "model": "Tuned_Ridge",
        "MAE_t_ha": ridge_mae,
        "RMSE_t_ha": ridge_rmse,
        "R2": ridge_r2,
    },
])

comparison.to_csv(
    OUTDIR / "final_model_comparison.csv",
    index=False
)


print("\n" + "=" * 80)
print("FINAL UNTOUCHED TEST-SET RESULTS")
print("=" * 80)

print(
    f"\nTraining-mean baseline"
    f"\n  MAE  = {baseline_mae:.4f} t/ha"
    f"\n  RMSE = {baseline_rmse:.4f} t/ha"
    f"\n  R²   = {baseline_r2:.4f}"
)

print(
    f"\nTuned Ridge"
    f"\n  alpha = {best_alpha}"
    f"\n  MAE   = {ridge_mae:.4f} t/ha"
    f"\n  RMSE  = {ridge_rmse:.4f} t/ha"
    f"\n  R²    = {ridge_r2:.4f}"
)


# ============================================================
# PREDICTION DATASET
# ============================================================

pred = test.copy()

pred["predicted_yield"] = predictions

pred["error"] = (
    pred["predicted_yield"]
    - pred[TARGET]
)

pred["absolute_error"] = (
    pred["error"].abs()
)

pred["percentage_error"] = np.where(
    pred[TARGET] != 0,
    (
        pred["absolute_error"]
        / pred[TARGET].abs()
    ) * 100,
    np.nan
)

pred.to_csv(
    OUTDIR / "test_predictions.csv",
    index=False
)


# ============================================================
# YEAR-WISE ERROR ANALYSIS
# ============================================================

year_rows = []

for year, group in pred.groupby("year"):

    mae, rmse, r2 = metrics(
        group[TARGET],
        group["predicted_yield"]
    )

    year_rows.append({
        "year": year,
        "n": len(group),
        "MAE_t_ha": mae,
        "RMSE_t_ha": rmse,
        "R2": r2,
        "mean_actual": group[TARGET].mean(),
        "mean_predicted": group[
            "predicted_yield"
        ].mean(),
        "mean_error": group["error"].mean(),
    })


year_results = pd.DataFrame(
    year_rows
)

year_results.to_csv(
    OUTDIR / "year_wise_error.csv",
    index=False
)


# ============================================================
# DISTRICT-WISE ERROR ANALYSIS
# ============================================================

district_rows = []

for district, group in pred.groupby(
    "district"
):

    mae, rmse, r2 = metrics(
        group[TARGET],
        group["predicted_yield"]
    )

    district_rows.append({
        "district": district,
        "n": len(group),
        "MAE_t_ha": mae,
        "RMSE_t_ha": rmse,
        "R2": r2,
        "mean_actual": group[TARGET].mean(),
        "mean_predicted": group[
            "predicted_yield"
        ].mean(),
        "mean_error": group["error"].mean(),
    })


district_results = pd.DataFrame(
    district_rows
).sort_values(
    "MAE_t_ha"
)

district_results.to_csv(
    OUTDIR / "district_wise_error.csv",
    index=False
)


# ============================================================
# SEASON-WISE ERROR ANALYSIS
# ============================================================

season_rows = []

for season, group in pred.groupby(
    "season"
):

    mae, rmse, r2 = metrics(
        group[TARGET],
        group["predicted_yield"]
    )

    season_rows.append({
        "season": season,
        "n": len(group),
        "MAE_t_ha": mae,
        "RMSE_t_ha": rmse,
        "R2": r2,
        "mean_actual": group[TARGET].mean(),
        "mean_predicted": group[
            "predicted_yield"
        ].mean(),
        "mean_error": group["error"].mean(),
    })


season_results = pd.DataFrame(
    season_rows
).sort_values(
    "MAE_t_ha"
)

season_results.to_csv(
    OUTDIR / "season_wise_error.csv",
    index=False
)


# ============================================================
# ERROR SUMMARY
# ============================================================

print("\n" + "-" * 80)
print("YEAR-WISE RESULTS")
print("-" * 80)

print(
    year_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\n" + "-" * 80)
print("SEASON-WISE RESULTS")
print("-" * 80)

print(
    season_results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\n" + "-" * 80)
print("LARGEST DISTRICT ERRORS")
print("-" * 80)

print(
    district_results
    .sort_values("MAE_t_ha", ascending=False)
    .head(10)
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# ERROR DISTRIBUTION
# ============================================================

error_summary = pd.DataFrame([
    {
        "metric": "Mean error",
        "value": pred["error"].mean()
    },
    {
        "metric": "Median error",
        "value": pred["error"].median()
    },
    {
        "metric": "Mean absolute error",
        "value": pred["absolute_error"].mean()
    },
    {
        "metric": "Maximum absolute error",
        "value": pred["absolute_error"].max()
    },
    {
        "metric": "Prediction std",
        "value": pred["predicted_yield"].std()
    },
    {
        "metric": "Actual std",
        "value": pred[TARGET].std()
    },
])

error_summary.to_csv(
    OUTDIR / "error_summary.csv",
    index=False
)


# ============================================================
# SAVE SELECTED MODEL
# ============================================================

import joblib

joblib.dump(
    final_model,
    OUTDIR / "tuned_ridge_model.joblib"
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 80)
print("RIDGE ANALYSIS COMPLETE")
print("=" * 80)

print("\nOutputs:")
print(
    f"  {OUTDIR / 'ridge_cv_results.csv'}"
)
print(
    f"  {OUTDIR / 'final_model_comparison.csv'}"
)
print(
    f"  {OUTDIR / 'test_predictions.csv'}"
)
print(
    f"  {OUTDIR / 'year_wise_error.csv'}"
)
print(
    f"  {OUTDIR / 'district_wise_error.csv'}"
)
print(
    f"  {OUTDIR / 'season_wise_error.csv'}"
)
print(
    f"  {OUTDIR / 'error_summary.csv'}"
)
print(
    f"  {OUTDIR / 'tuned_ridge_model.joblib'}"
)