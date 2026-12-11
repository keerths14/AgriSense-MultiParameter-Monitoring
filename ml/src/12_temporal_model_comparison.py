"""
AgriSense - Temporal Model Comparison

Purpose
-------
Controlled model-selection experiment for rice-yield prediction.

Temporal protocol
-----------------
Training period : 1997-2016
Test period     : 2017-2022

IMPORTANT
---------
The 2017-2022 test set is NEVER used for hyperparameter selection.

Models
------
1. Training-mean baseline
2. Ridge
3. Random Forest
4. Gradient Boosting

Feature scenarios
-----------------
A. Agriculture-only
   district + season + area

B. Agriculture + progressive weather
   district + season + area
   + 25% season weather
   + 50% season weather
   + 75% season weather
   + 100% season weather

The weather scenarios are evaluated separately.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    TimeSeriesSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)


# ============================================================
# PATHS
# ============================================================

INPUT = Path(
    "data/modelling/progressive/"
    "rice_yield_progressive_weather.csv"
)

OUTDIR = Path(
    "results/temporal_model_comparison"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_DIR = OUTDIR / "models"
MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET = "yield"


# ============================================================
# SETTINGS
# ============================================================

TRAIN_END_YEAR = 2016
TEST_START_YEAR = 2017

N_SPLITS = 5

RANDOM_STATE = 42


# ============================================================
# PRINT HEADER
# ============================================================

print("=" * 80)
print("AGRISENSE - TEMPORAL MODEL COMPARISON")
print("=" * 80)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(INPUT)

print(
    f"Rows loaded: {len(df):,}"
)


# ============================================================
# BASIC VALIDATION
# ============================================================

df["year"] = pd.to_numeric(
    df["year"],
    errors="coerce"
)

df["area"] = pd.to_numeric(
    df["area"],
    errors="coerce"
)

df[TARGET] = pd.to_numeric(
    df[TARGET],
    errors="coerce"
)

df = df.dropna(
    subset=[
        "year",
        TARGET,
    ]
).copy()

df["year"] = df[
    "year"
].astype(int)


print(
    f"Rows after validation: {len(df):,}"
)


# ============================================================
# WEATHER COLUMN DEFINITIONS
# ============================================================

weather_prefixes = [
    "temperature_mean_c",
    "temperature_max_c",
    "temperature_min_c",
    "humidity_mean_pct",
    "rainfall_total_mm",
    "rainfall_mean_mm_day",
    "solar_mean_mj_m2_day",
    "wind_mean_ms",
    "dew_point_mean_c",
]


weather_features = []

for prefix in weather_prefixes:

    for pct in [
        "25pct",
        "50pct",
        "75pct",
        "100pct",
    ]:

        column = f"{prefix}_{pct}"

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            weather_features.append(
                column
            )


# ============================================================
# TEMPORAL SPLIT
# ============================================================

train = df[
    df["year"] <= TRAIN_END_YEAR
].copy()

test = df[
    df["year"] >= TEST_START_YEAR
].copy()


print("\n" + "-" * 80)
print("TEMPORAL SPLIT")
print("-" * 80)

print(
    f"Training rows : {len(train):,}"
)

print(
    f"Testing rows  : {len(test):,}"
)

print(
    f"Training years: "
    f"{train['year'].min()}-"
    f"{train['year'].max()}"
)

print(
    f"Testing years : "
    f"{test['year'].min()}-"
    f"{test['year'].max()}"
)


# ============================================================
# TARGET
# ============================================================

y_train = train[TARGET].copy()
y_test = test[TARGET].copy()


# ============================================================
# FEATURE SCENARIOS
# ============================================================

agriculture_features = [
    "district",
    "season",
    "area",
]


scenario_features = {

    "Agriculture_only":
        agriculture_features,

    "Weather_25pct":
        agriculture_features
        + [
            x for x in weather_features
            if x.endswith("_25pct")
        ],

    "Weather_50pct":
        agriculture_features
        + [
            x for x in weather_features
            if x.endswith("_50pct")
        ],

    "Weather_75pct":
        agriculture_features
        + [
            x for x in weather_features
            if x.endswith("_75pct")
        ],

    "Weather_100pct":
        agriculture_features
        + [
            x for x in weather_features
            if x.endswith("_100pct")
        ],
}


# ============================================================
# PREPROCESSOR
# ============================================================

def make_preprocessor(features):

    categorical_features = [
        x for x in features
        if x in [
            "district",
            "season",
        ]
    ]

    numerical_features = [
        x for x in features
        if x not in categorical_features
    ]

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median"
            )
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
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

    return (
        preprocessor,
        categorical_features,
        numerical_features,
    )


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def get_models():

    return {

        "Ridge": (
            Ridge(),
            {
                "model__alpha": [
                    0.001,
                    0.01,
                    0.1,
                    1.0,
                    10.0,
                    100.0,
                ]
            }
        ),

        "RandomForest": (
            RandomForestRegressor(
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            {
                "model__n_estimators": [
                    300,
                    500,
                ],

                "model__max_features": [
                    "sqrt",
                    0.7,
                ],

                "model__min_samples_leaf": [
                    1,
                    2,
                    5,
                ],
            }
        ),

        "GradientBoosting": (
            GradientBoostingRegressor(
                random_state=RANDOM_STATE,
            ),
            {
                "model__n_estimators": [
                    100,
                    300,
                ],

                "model__learning_rate": [
                    0.03,
                    0.05,
                    0.1,
                ],

                "model__max_depth": [
                    1,
                    2,
                    3,
                ],

                "model__min_samples_leaf": [
                    2,
                    5,
                ],
            }
        ),
    }


# ============================================================
# TEMPORAL CROSS VALIDATION
# ============================================================

tscv = TimeSeriesSplit(
    n_splits=N_SPLITS
)


# ============================================================
# STORAGE
# ============================================================

cv_records = []

final_records = []

prediction_records = []


# ============================================================
# BASELINE
# ============================================================

print("\n" + "=" * 80)
print("TRAINING-MEAN BASELINE")
print("=" * 80)

train_mean = y_train.mean()

baseline_predictions = np.full(
    len(y_test),
    train_mean
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        baseline_predictions
    )
)

baseline_r2 = r2_score(
    y_test,
    baseline_predictions
)

print(
    f"Training mean : {train_mean:.4f} t/ha"
)

print(
    f"Test MAE       : {baseline_mae:.4f}"
)

print(
    f"Test RMSE      : {baseline_rmse:.4f}"
)

print(
    f"Test R²        : {baseline_r2:.4f}"
)

final_records.append({
    "scenario": "Baseline",
    "model": "Training_mean",
    "cv_mae": np.nan,
    "test_mae": baseline_mae,
    "test_rmse": baseline_rmse,
    "test_r2": baseline_r2,
    "best_params": "None",
})


# ============================================================
# MODEL EXPERIMENTS
# ============================================================

for scenario, features in scenario_features.items():

    print("\n" + "=" * 80)
    print(
        f"SCENARIO: {scenario}"
    )
    print("=" * 80)

    print(
        f"Feature count: {len(features)}"
    )

    print(
        "Features:"
    )

    for feature in features:
        print(
            f"  - {feature}"
        )

    X_train = train[
        features
    ].copy()

    X_test = test[
        features
    ].copy()

    (
        preprocessor,
        categorical_features,
        numerical_features,
    ) = make_preprocessor(
        features
    )

    print(
        f"\nCategorical features: "
        f"{len(categorical_features)}"
    )

    print(
        f"Numerical features: "
        f"{len(numerical_features)}"
    )

    models = get_models()

    for model_name, (
        estimator,
        param_grid,
    ) in models.items():

        print(
            f"\nRunning {model_name}..."
        )

        pipeline = Pipeline([
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                estimator
            ),
        ])

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="neg_mean_absolute_error",
            cv=tscv,
            n_jobs=-1,
            return_train_score=True,
        )

        grid.fit(
            X_train,
            y_train
        )

        best_cv_mae = (
            -grid.best_score_
        )

        best_model = (
            grid.best_estimator_
        )

        predictions = (
            best_model.predict(
                X_test
            )
        )

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        print(
            f"CV MAE={best_cv_mae:.4f}"
        )

        print(
            f"TEST MAE={mae:.4f}"
        )

        print(
            f"TEST RMSE={rmse:.4f}"
        )

        print(
            f"TEST R²={r2:.4f}"
        )

        print(
            f"Best parameters:"
        )

        print(
            grid.best_params_
        )


        # ----------------------------------------------------
        # SAVE CV SEARCH
        # ----------------------------------------------------

        cv_df = pd.DataFrame(
            grid.cv_results_
        )

        cv_df[
            "scenario"
        ] = scenario

        cv_df[
            "model"
        ] = model_name

        cv_df[
            "CV_MAE"
        ] = -cv_df[
            "mean_test_score"
        ]

        cv_df[
            "CV_MAE_std"
        ] = cv_df[
            "std_test_score"
        ]

        cv_records.append(
            cv_df[
                [
                    "scenario",
                    "model",
                    "params",
                    "CV_MAE",
                    "CV_MAE_std",
                    "rank_test_score",
                ]
            ]
        )


        # ----------------------------------------------------
        # FINAL RESULT
        # ----------------------------------------------------

        final_records.append({
            "scenario": scenario,
            "model": model_name,
            "cv_mae": best_cv_mae,
            "test_mae": mae,
            "test_rmse": rmse,
            "test_r2": r2,
            "best_params": str(
                grid.best_params_
            ),
        })


        # ----------------------------------------------------
        # PREDICTIONS
        # ----------------------------------------------------

        temp_predictions = test[
            [
                "district",
                "year",
                "season",
                "area",
                TARGET,
            ]
        ].copy()

        temp_predictions[
            "predicted_yield"
        ] = predictions

        temp_predictions[
            "error"
        ] = (
            temp_predictions[
                "predicted_yield"
            ]
            - temp_predictions[
                TARGET
            ]
        )

        temp_predictions[
            "absolute_error"
        ] = (
            temp_predictions[
                "error"
            ].abs()
        )

        temp_predictions[
            "scenario"
        ] = scenario

        temp_predictions[
            "model"
        ] = model_name

        prediction_records.append(
            temp_predictions
        )


        # ----------------------------------------------------
        # SAVE MODEL
        # ----------------------------------------------------

        safe_name = (
            f"{scenario}_{model_name}"
            .replace(
                " ",
                "_"
            )
        )

        joblib.dump(
            best_model,
            MODEL_DIR
            / f"{safe_name}.joblib"
        )


# ============================================================
# SAVE CV RESULTS
# ============================================================

all_cv = pd.concat(
    cv_records,
    ignore_index=True
)

all_cv.to_csv(
    OUTDIR / "all_cv_results.csv",
    index=False
)


# ============================================================
# SAVE FINAL RESULTS
# ============================================================

final_df = pd.DataFrame(
    final_records
)

final_df.to_csv(
    OUTDIR / "final_test_results.csv",
    index=False
)


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 80)
print("FINAL TEST-SET COMPARISON")
print("=" * 80)

display_columns = [
    "scenario",
    "model",
    "cv_mae",
    "test_mae",
    "test_rmse",
    "test_r2",
]

print(
    final_df[
        display_columns
    ]
    .sort_values(
        "test_mae"
    )
    .to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# SAVE ALL PREDICTIONS
# ============================================================

all_predictions = pd.concat(
    prediction_records,
    ignore_index=True
)

all_predictions.to_csv(
    OUTDIR / "all_test_predictions.csv",
    index=False
)


# ============================================================
# ERROR ANALYSIS FOR EVERY MODEL
# ============================================================

error_records = []


for (
    scenario,
    model,
), group in all_predictions.groupby(
    [
        "scenario",
        "model",
    ]
):

    # --------------------------------------------------------
    # YEAR
    # --------------------------------------------------------

    for year, year_group in group.groupby(
        "year"
    ):

        error_records.append({
            "scenario": scenario,
            "model": model,
            "group_type": "year",
            "group": str(year),
            "n": len(year_group),
            "MAE_t_ha": mean_absolute_error(
                year_group[TARGET],
                year_group["predicted_yield"]
            ),
            "RMSE_t_ha": np.sqrt(
                mean_squared_error(
                    year_group[TARGET],
                    year_group["predicted_yield"]
                )
            ),
            "mean_error": year_group[
                "error"
            ].mean(),
        })


    # --------------------------------------------------------
    # SEASON
    # --------------------------------------------------------

    for season, season_group in group.groupby(
        "season"
    ):

        error_records.append({
            "scenario": scenario,
            "model": model,
            "group_type": "season",
            "group": season,
            "n": len(season_group),
            "MAE_t_ha": mean_absolute_error(
                season_group[TARGET],
                season_group["predicted_yield"]
            ),
            "RMSE_t_ha": np.sqrt(
                mean_squared_error(
                    season_group[TARGET],
                    season_group["predicted_yield"]
                )
            ),
            "mean_error": season_group[
                "error"
            ].mean(),
        })


    # --------------------------------------------------------
    # DISTRICT
    # --------------------------------------------------------

    for district, district_group in group.groupby(
        "district"
    ):

        error_records.append({
            "scenario": scenario,
            "model": model,
            "group_type": "district",
            "group": district,
            "n": len(district_group),
            "MAE_t_ha": mean_absolute_error(
                district_group[TARGET],
                district_group["predicted_yield"]
            ),
            "RMSE_t_ha": np.sqrt(
                mean_squared_error(
                    district_group[TARGET],
                    district_group["predicted_yield"]
                )
            ),
            "mean_error": district_group[
                "error"
            ].mean(),
        })


error_df = pd.DataFrame(
    error_records
)

error_df.to_csv(
    OUTDIR / "group_error_analysis.csv",
    index=False
)


# ============================================================
# BASELINE PREDICTIONS
# ============================================================

baseline_prediction_df = test[
    [
        "district",
        "year",
        "season",
        "area",
        TARGET,
    ]
].copy()

baseline_prediction_df[
    "predicted_yield"
] = baseline_predictions

baseline_prediction_df[
    "error"
] = (
    baseline_prediction_df[
        "predicted_yield"
    ]
    - baseline_prediction_df[
        TARGET
    ]
)

baseline_prediction_df[
    "absolute_error"
] = (
    baseline_prediction_df[
        "error"
    ].abs()
)

baseline_prediction_df[
    "scenario"
] = "Baseline"

baseline_prediction_df[
    "model"
] = "Training_mean"

baseline_prediction_df.to_csv(
    OUTDIR / "baseline_predictions.csv",
    index=False
)


# ============================================================
# BASELINE VS BEST MODEL IMPROVEMENT
# ============================================================

non_baseline = final_df[
    final_df["scenario"] != "Baseline"
].copy()

if len(non_baseline) > 0:

    best_row = (
        non_baseline
        .sort_values("test_mae")
        .iloc[0]
    )

    improvement = (
        (
            baseline_mae
            - best_row["test_mae"]
        )
        / baseline_mae
    ) * 100

    print("\n" + "-" * 80)
    print("BEST MODEL VS BASELINE")
    print("-" * 80)

    print(
        f"Model    : "
        f"{best_row['scenario']} / "
        f"{best_row['model']}"
    )

    print(
        f"Baseline MAE : "
        f"{baseline_mae:.4f}"
    )

    print(
        f"Model MAE    : "
        f"{best_row['test_mae']:.4f}"
    )

    print(
        f"MAE change   : "
        f"{improvement:.2f}%"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("TEMPORAL MODEL COMPARISON COMPLETE")
print("=" * 80)

print("\nResults saved to:")

print(
    OUTDIR / "all_cv_results.csv"
)

print(
    OUTDIR / "final_test_results.csv"
)

print(
    OUTDIR / "all_test_predictions.csv"
)

print(
    OUTDIR / "group_error_analysis.csv"
)

print(
    OUTDIR / "baseline_predictions.csv"
)

print(
    MODEL_DIR
)

print("\nIMPORTANT:")
print(
    "2017-2022 was kept completely outside "
    "hyperparameter selection."
)

print(
    "Do NOT tune further based on the "
    "2017-2022 test results."
)