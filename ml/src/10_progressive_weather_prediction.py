# =============================================================================
# AGRISENSE — PROGRESSIVE WEATHER PREDICTION
# =============================================================================
#
# Purpose:
#   Evaluate rice-yield prediction as progressively more observed
#   growing-season weather becomes available.
#
# Scenarios:
#   1. Agriculture only
#   2. Agriculture + first 25% of season weather
#   3. Agriculture + first 50% of season weather
#   4. Agriculture + first 75% of season weather
#   5. Agriculture + 100% of season weather
#
# Temporal split:
#   Train: 1997–2016
#   Test : 2017–2022
#
# Actual dataset columns:
#   district
#   year
#   season
#   area
#   yield
#
# NO synthetic weather is used.
#
# =============================================================================


# =============================================================================
# IMPORTS
# =============================================================================

import os
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    OneHotEncoder
)

from sklearn.pipeline import (
    Pipeline
)

from sklearn.impute import (
    SimpleImputer
)

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

from sklearn.linear_model import (
    Ridge
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# =============================================================================
# PATHS
# =============================================================================

DATA = (
    "data/modelling/progressive/"
    "rice_yield_progressive_weather.csv"
)

OUTPUT_DIR = (
    "results/progressive_weather"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =============================================================================
# CONFIGURATION
# =============================================================================

TARGET = "yield"

TRAIN_START = 1997
TRAIN_END = 2016

TEST_START = 2017
TEST_END = 2022

RANDOM_STATE = 42


# =============================================================================
# LOAD DATA
# =============================================================================

print("=" * 80)
print("AGRISENSE — PROGRESSIVE WEATHER PREDICTION")
print("=" * 80)

print(
    "\nLoading dataset..."
)

df = pd.read_csv(
    DATA
)


# =============================================================================
# STANDARDIZE COLUMN NAMES
# =============================================================================

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(
        " ",
        "_"
    )
)


print(
    f"Rows loaded: {len(df):,}"
)


# =============================================================================
# CHECK REQUIRED COLUMNS
# =============================================================================

required_columns = [

    "district",
    "year",
    "season",
    "area",
    "yield",
    "progressive_weather_status"

]


missing_columns = [

    column
    for column in required_columns
    if column not in df.columns

]


if missing_columns:

    print(
        "\nERROR — Missing required columns:"
    )

    for column in missing_columns:

        print(
            f"  - {column}"
        )

    print(
        "\nAvailable columns:"
    )

    for column in df.columns:

        print(
            f"  - {column}"
        )

    raise ValueError(
        "Required columns are missing."
    )


# =============================================================================
# FILTER MATCHED NASA RECORDS
# =============================================================================

print(
    "\nFiltering to successfully matched NASA "
    "weather records..."
)

df = df[
    df[
        "progressive_weather_status"
    ]
    ==
    "matched"
].copy()


print(
    f"Matched rows: {len(df):,}"
)


# =============================================================================
# EXPLICIT DATA TYPE HANDLING
# =============================================================================
#
# IMPORTANT:
#
# Do NOT use pandas dtype to decide whether a field is categorical.
#
# district and season are categorical by definition.
# area and yield are numerical by definition.
#
# =============================================================================

df["district"] = (
    df["district"]
    .astype(str)
    .str.strip()
)


df["season"] = (
    df["season"]
    .astype(str)
    .str.strip()
)


df["year"] = pd.to_numeric(
    df["year"],
    errors="coerce"
)


df["area"] = pd.to_numeric(
    df["area"],
    errors="coerce"
)


df["yield"] = pd.to_numeric(
    df["yield"],
    errors="coerce"
)


# =============================================================================
# CONVERT WEATHER COLUMNS TO NUMERIC
# =============================================================================

weather_columns = [

    column

    for column in df.columns

    if (
        column.startswith(
            "temperature_"
        )
        or
        column.startswith(
            "humidity_"
        )
        or
        column.startswith(
            "rainfall_"
        )
        or
        column.startswith(
            "solar_"
        )
        or
        column.startswith(
            "wind_"
        )
        or
        column.startswith(
            "dew_point_"
        )
    )

]


for column in weather_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# =============================================================================
# REMOVE INVALID TARGET/YEAR
# =============================================================================

before = len(df)

df = df[
    df["year"].notna()
    &
    df["yield"].notna()
].copy()

removed = (
    before
    -
    len(df)
)

print(
    f"Invalid year/yield rows removed: "
    f"{removed}"
)


df["year"] = (
    df["year"]
    .astype(int)
)


# =============================================================================
# DATASET SUMMARY
# =============================================================================

print(
    "\n" + "-" * 80
)

print(
    "DATASET SUMMARY"
)

print(
    "-" * 80
)

print(
    f"Rows       : {len(df):,}"
)

print(
    f"Districts  : {df['district'].nunique()}"
)

print(
    f"Years      : "
    f"{df['year'].min()}–"
    f"{df['year'].max()}"
)

print(
    f"Yield mean : "
    f"{df['yield'].mean():.4f}"
)

print(
    f"Yield std  : "
    f"{df['yield'].std():.4f}"
)


# =============================================================================
# TEMPORAL SPLIT
# =============================================================================

train = df[
    (
        df["year"] >= TRAIN_START
    )
    &
    (
        df["year"] <= TRAIN_END
    )
].copy()


test = df[
    (
        df["year"] >= TEST_START
    )
    &
    (
        df["year"] <= TEST_END
    )
].copy()


print(
    "\n" + "-" * 80
)

print(
    "TEMPORAL SPLIT"
)

print(
    "-" * 80
)

print(
    f"Training rows : {len(train):,}"
)

print(
    f"Testing rows  : {len(test):,}"
)

print(
    f"Training years: "
    f"{train['year'].min()}–"
    f"{train['year'].max()}"
)

print(
    f"Testing years : "
    f"{test['year'].min()}–"
    f"{test['year'].max()}"
)


# =============================================================================
# BASE AGRICULTURAL FEATURES
# =============================================================================

AGRICULTURE = [

    "district",

    "season",

    "area"

]


# =============================================================================
# WEATHER FEATURE FUNCTION
# =============================================================================

def get_weather_features(
    percentage
):

    suffix = (
        f"{percentage}pct"
    )

    candidates = [

        f"temperature_mean_c_{suffix}",

        f"temperature_max_c_{suffix}",

        f"temperature_min_c_{suffix}",

        f"humidity_mean_pct_{suffix}",

        f"rainfall_total_mm_{suffix}",

        f"rainfall_mean_mm_day_{suffix}",

        f"solar_mean_mj_m2_day_{suffix}",

        f"wind_mean_ms_{suffix}",

        f"dew_point_mean_c_{suffix}"

    ]

    return [

        column

        for column in candidates

        if column in df.columns

    ]


# =============================================================================
# SCENARIOS
# =============================================================================

SCENARIOS = {

    "Agriculture_only":

        [],


    "Weather_25pct":

        get_weather_features(
            25
        ),


    "Weather_50pct":

        get_weather_features(
            50
        ),


    "Weather_75pct":

        get_weather_features(
            75
        ),


    "Weather_100pct":

        get_weather_features(
            100
        )

}


# =============================================================================
# PRINT SCENARIOS
# =============================================================================

print(
    "\n" + "-" * 80
)

print(
    "PROGRESSIVE WEATHER SCENARIOS"
)

print(
    "-" * 80
)


for scenario, weather_features in SCENARIOS.items():

    features = (

        AGRICULTURE
        +
        weather_features

    )

    print(
        f"\n{scenario}"
    )

    print(
        f"Feature count: "
        f"{len(features)}"
    )


    if weather_features:

        print(
            "Weather features:"
        )

        for feature in weather_features:

            print(
                f"  - {feature}"
            )

    else:

        print(
            "Weather features:"
        )

        print(
            "  - None"
        )


# =============================================================================
# MODELS
# =============================================================================

MODELS = {

    "Ridge":

        Ridge(
            alpha=1.0
        ),


    "RandomForest":

        RandomForestRegressor(

            n_estimators=500,

            random_state=RANDOM_STATE,

            n_jobs=-1,

            max_features="sqrt",

            min_samples_leaf=2

        ),


    "ExtraTrees":

        ExtraTreesRegressor(

            n_estimators=500,

            random_state=RANDOM_STATE,

            n_jobs=-1,

            max_features="sqrt",

            min_samples_leaf=2

        ),


    "GradientBoosting":

        GradientBoostingRegressor(

            n_estimators=300,

            learning_rate=0.03,

            max_depth=2,

            random_state=RANDOM_STATE

        )

}


# =============================================================================
# RESULTS
# =============================================================================

results = []


# =============================================================================
# RUN EXPERIMENT
# =============================================================================

for scenario, weather_features in SCENARIOS.items():

    print(
        "\n" + "=" * 80
    )

    print(
        f"SCENARIO: {scenario}"
    )

    print(
        "=" * 80
    )


    # -------------------------------------------------------------------------
    # Feature list
    # -------------------------------------------------------------------------

    features = (

        AGRICULTURE
        +
        weather_features

    )

    features = list(
        dict.fromkeys(
            features
        )
    )


    # -------------------------------------------------------------------------
    # Verify features
    # -------------------------------------------------------------------------

    missing_features = [

        feature

        for feature in features

        if feature not in train.columns

    ]


    if missing_features:

        print(
            "\nERROR — Missing features:"
        )

        for feature in missing_features:

            print(
                f"  - {feature}"
            )

        continue


    # -------------------------------------------------------------------------
    # Explicit feature types
    # -------------------------------------------------------------------------

    categorical_features = [

        feature

        for feature in features

        if feature in [
            "district",
            "season"
        ]

    ]


    numerical_features = [

        feature

        for feature in features

        if feature not in categorical_features

    ]


    print(
        f"Feature count       : "
        f"{len(features)}"
    )

    print(
        f"Categorical features: "
        f"{len(categorical_features)}"
    )

    print(
        f"Numerical features  : "
        f"{len(numerical_features)}"
    )


    # -------------------------------------------------------------------------
    # Prepare X/y
    # -------------------------------------------------------------------------

    X_train = train[
        features
    ].copy()


    X_test = test[
        features
    ].copy()


    y_train = train[
        TARGET
    ].copy()


    y_test = test[
        TARGET
    ].copy()


    # -------------------------------------------------------------------------
    # Categorical preprocessing
    # -------------------------------------------------------------------------

    categorical_pipeline = Pipeline([

        (
            "imputer",

            SimpleImputer(
                strategy="most_frequent"
            )

        ),

        (
            "onehot",

            OneHotEncoder(
                handle_unknown="ignore"
            )

        )

    ])


    # -------------------------------------------------------------------------
    # Numerical preprocessing
    # -------------------------------------------------------------------------

    numerical_pipeline = Pipeline([

        (
            "imputer",

            SimpleImputer(
                strategy="median"
            )

        )

    ])


    # -------------------------------------------------------------------------
    # Combined preprocessing
    # -------------------------------------------------------------------------

    preprocessor = ColumnTransformer(

        [

            (
                "categorical",

                categorical_pipeline,

                categorical_features

            ),

            (
                "numerical",

                numerical_pipeline,

                numerical_features

            )

        ]

    )


    # -------------------------------------------------------------------------
    # Run models
    # -------------------------------------------------------------------------

    for model_name, model in MODELS.items():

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

                model

            )

        ])


        # ---------------------------------------------------------------------
        # Train
        # ---------------------------------------------------------------------

        pipeline.fit(

            X_train,

            y_train

        )


        # ---------------------------------------------------------------------
        # Predict
        # ---------------------------------------------------------------------

        prediction = pipeline.predict(

            X_test

        )


        # ---------------------------------------------------------------------
        # Metrics
        # ---------------------------------------------------------------------

        mae = mean_absolute_error(

            y_test,

            prediction

        )


        rmse = np.sqrt(

            mean_squared_error(

                y_test,

                prediction

            )

        )


        r2 = r2_score(

            y_test,

            prediction

        )


        # ---------------------------------------------------------------------
        # Print result
        # ---------------------------------------------------------------------

        print(

            f"{model_name:<20}"

            f" MAE={mae:.4f}"

            f" | RMSE={rmse:.4f}"

            f" | R²={r2:.4f}"

        )


        # ---------------------------------------------------------------------
        # Store result
        # ---------------------------------------------------------------------

        results.append({

            "scenario":

                scenario,

            "model":

                model_name,

            "MAE_t_ha":

                mae,

            "RMSE_t_ha":

                rmse,

            "R2":

                r2,

            "feature_count":

                len(features),

            "train_rows":

                len(train),

            "test_rows":

                len(test),

            "train_start":

                TRAIN_START,

            "train_end":

                TRAIN_END,

            "test_start":

                TEST_START,

            "test_end":

                TEST_END

        })


# =============================================================================
# CREATE RESULTS DATAFRAME
# =============================================================================

results_df = pd.DataFrame(
    results
)


# =============================================================================
# SORT RESULTS
# =============================================================================

if not results_df.empty:

    results_df = results_df.sort_values(

        [
            "MAE_t_ha",
            "RMSE_t_ha"
        ],

        ascending=True

    )


# =============================================================================
# SAVE RESULTS
# =============================================================================

output_file = os.path.join(

    OUTPUT_DIR,

    "progressive_weather_results.csv"

)


results_df.to_csv(

    output_file,

    index=False

)


# =============================================================================
# SCENARIO SUMMARY
# =============================================================================

if not results_df.empty:

    scenario_summary = (

        results_df

        .groupby(
            "scenario",
            as_index=False
        )

        .agg(

            best_MAE_t_ha=(
                "MAE_t_ha",
                "min"
            ),

            best_RMSE_t_ha=(
                "RMSE_t_ha",
                "min"
            ),

            best_R2=(
                "R2",
                "max"
            )

        )

    )


    scenario_summary_file = os.path.join(

        OUTPUT_DIR,

        "progressive_weather_scenario_summary.csv"

    )


    scenario_summary.to_csv(

        scenario_summary_file,

        index=False

    )


# =============================================================================
# FINAL OUTPUT
# =============================================================================

print(
    "\n" + "=" * 80
)

print(
    "PROGRESSIVE WEATHER EXPERIMENT COMPLETE"
)

print(
    "=" * 80
)


if results_df.empty:

    print(
        "\nNo model results were generated."
    )

else:

    print(
        "\nFULL RESULTS:"
    )

    print(
        results_df.to_string(
            index=False
        )
    )


print(
    "\nResults saved to:"
)

print(
    output_file
)


# =============================================================================
# BEST BENCHMARK ROW
# =============================================================================

if not results_df.empty:

    print(
        "\n" + "-" * 80
    )

    print(
        "LOWEST-MAE BENCHMARK RESULT"
    )

    print(
        "-" * 80
    )

    best = results_df.iloc[0]


    print(
        f"Scenario : "
        f"{best['scenario']}"
    )

    print(
        f"Model    : "
        f"{best['model']}"
    )

    print(
        f"MAE      : "
        f"{best['MAE_t_ha']:.4f}"
    )

    print(
        f"RMSE     : "
        f"{best['RMSE_t_ha']:.4f}"
    )

    print(
        f"R²       : "
        f"{best['R2']:.4f}"
    )


    print(
        "\nThis is a benchmark result on the fixed "
        "2017–2022 temporal holdout."
    )

    print(
        "It is NOT yet the final tuned production model."
    )


print(
    "\nDONE."
)