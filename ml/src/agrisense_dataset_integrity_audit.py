"""
AgriSense - Dataset Integrity & Leakage Audit
==============================================

Purpose
-------
Publication-grade audit of the historical rice-yield modelling dataset.

Checks:
    1. Dataset structure
    2. Missing values
    3. Exact duplicates
    4. Conceptual duplicates
    5. District / season structure
    6. "Total" season investigation
    7. Target distribution
    8. Target outliers
    9. Temporal distribution
    10. District-year-season uniqueness
    11. Soil consistency
    12. Weather consistency
    13. Potential feature leakage
    14. Train/test temporal separation
    15. Feature availability
    16. Correlations with target
    17. Data-quality report

Input
-----
data/modelling/rice_yield_with_weather.csv

Output
------
results/
    dataset_audit_summary.csv
    missing_values.csv
    season_distribution.csv
    district_distribution.csv
    year_distribution.csv
    conceptual_duplicates.csv
    soil_consistency.csv
    weather_summary.csv
    target_statistics.csv
    target_outliers.csv
    feature_target_correlations.csv
    leakage_audit.csv
    train_test_audit.csv

Author
------
AgriSense / Open Lab1
"""

# ============================================================
# IMPORTS
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd


warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/modelling/rice_yield_with_weather.csv"

OUTPUT_DIR = "results"


TRAIN_END_YEAR = 2016

TEST_START_YEAR = 2017


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("\n" + "=" * 80)

print(
    "AGRISENSE DATASET INTEGRITY & LEAKAGE AUDIT"
)

print("=" * 80)


# ============================================================
# CHECK DATASET
# ============================================================

if not os.path.exists(DATA_PATH):

    raise FileNotFoundError(

        "\nDataset not found:\n"

        f"{DATA_PATH}\n\n"

        "Run this script from the project root:\n"

        "smart_farming_ai> "
        "python src\\agrisense_dataset_integrity_audit.py"

    )


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv(
    DATA_PATH
)


print(
    f"Dataset shape: {df.shape}"
)


# ============================================================
# BASIC INFORMATION
# ============================================================

print("\n" + "-" * 80)

print(
    "1. BASIC DATASET INFORMATION"
)

print("-" * 80)


print(
    "\nRows:",
    len(df)
)


print(
    "Columns:",
    len(df.columns)
)


print(
    "\nColumns:"
)


for i, column in enumerate(
    df.columns,
    start=1
):

    print(
        f"{i:02d}. {column}"
    )


# ============================================================
# DATA TYPES
# ============================================================

print("\n\nData types:")

print(
    df.dtypes.to_string()
)


# ============================================================
# YEAR PARSING
# ============================================================

print("\n" + "-" * 80)

print(
    "2. TEMPORAL STRUCTURE"
)

print("-" * 80)


if "year" not in df.columns:

    raise ValueError(
        "Column 'year' not found."
    )


df["year_start"] = (

    df["year"]
    .astype(str)
    .str.extract(
        r"(\d{4})",
        expand=False
    )

)


df["year_start"] = pd.to_numeric(

    df["year_start"],

    errors="coerce"

)


print(
    "\nUnique agricultural years:"
)


years = sorted(
    df["year_start"]
    .dropna()
    .unique()
)


print(
    years
)


print(
    "\nYear counts:"
)


year_counts = (

    df.groupby(
        "year_start"
    )
    .size()
    .reset_index(
        name="records"
    )

)


print(
    year_counts.to_string(
        index=False
    )
)


year_counts.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "year_distribution.csv"
    ),

    index=False

)


# ============================================================
# MISSING VALUES
# ============================================================

print("\n" + "-" * 80)

print(
    "3. MISSING-VALUE AUDIT"
)

print("-" * 80)


missing_table = pd.DataFrame({

    "Column":
        df.columns,

    "Missing_Count":
        [
            df[column].isna().sum()
            for column in df.columns
        ],

    "Missing_Percent":
        [
            df[column].isna().mean() * 100
            for column in df.columns
        ]

})


missing_table = (

    missing_table
    .sort_values(
        "Missing_Count",
        ascending=False
    )

)


print(
    missing_table.to_string(
        index=False
    )
)


missing_table.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "missing_values.csv"
    ),

    index=False

)


# ============================================================
# EXACT DUPLICATES
# ============================================================

print("\n" + "-" * 80)

print(
    "4. EXACT DUPLICATE AUDIT"
)

print("-" * 80)


duplicate_count = (

    df.drop(
        columns=["year_start"],
        errors="ignore"
    )
    .duplicated()
    .sum()

)


print(
    "Exact duplicate rows:",
    duplicate_count
)


# ============================================================
# CONCEPTUAL DUPLICATES
# ============================================================

print("\n" + "-" * 80)

print(
    "5. CONCEPTUAL DUPLICATE AUDIT"
)

print("-" * 80)


conceptual_keys = [

    [
        "district",
        "year"
    ],

    [
        "district",
        "year_start"
    ],

    [
        "district",
        "year",
        "season"
    ],

    [
        "district",
        "year_start",
        "season"
    ]

]


conceptual_results = []


for key_columns in conceptual_keys:

    available = all(

        column in df.columns

        for column in key_columns

    )


    if not available:

        continue


    grouped = (

        df
        .groupby(
            key_columns,
            dropna=False
        )
        .size()
        .reset_index(
            name="count"
        )

    )


    duplicated_groups = (

        grouped[
            grouped["count"] > 1
        ]

        .copy()

    )


    conceptual_results.append({

        "Key":
            " + ".join(
                key_columns
            ),

        "Unique_Groups":
            len(grouped),

        "Groups_With_Multiple_Rows":
            len(duplicated_groups),

        "Rows_In_Multiple_Groups":
            int(
                duplicated_groups["count"]
                .sum()
            )
            if len(duplicated_groups)
            else 0

    })


    if len(duplicated_groups):

        filename = (

            "conceptual_duplicates_"

            +

            "_".join(
                key_columns
            )

            +

            ".csv"

        )


        duplicated_groups.to_csv(

            os.path.join(
                OUTPUT_DIR,
                filename
            ),

            index=False

        )


conceptual_summary = pd.DataFrame(
    conceptual_results
)


print(
    conceptual_summary.to_string(
        index=False
    )
)


conceptual_summary.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "conceptual_duplicates.csv"
    ),

    index=False

)


# ============================================================
# DISTRICT STRUCTURE
# ============================================================

print("\n" + "-" * 80)

print(
    "6. DISTRICT STRUCTURE"
)

print("-" * 80)


if "district" in df.columns:

    district_counts = (

        df.groupby(
            "district"
        )
        .size()
        .reset_index(
            name="records"
        )
        .sort_values(
            "records",
            ascending=False
        )

    )


    print(
        "\nNumber of districts:",
        df["district"].nunique()
    )


    print(
        "\nDistrict record counts:"
    )


    print(
        district_counts.to_string(
            index=False
        )
    )


    district_counts.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "district_distribution.csv"
        ),

        index=False

    )


# ============================================================
# SEASON STRUCTURE
# ============================================================

print("\n" + "-" * 80)

print(
    "7. SEASON STRUCTURE"
)

print("-" * 80)


if "season" in df.columns:

    season_counts = (

        df.groupby(
            "season",
            dropna=False
        )
        .size()
        .reset_index(
            name="records"
        )
        .sort_values(
            "records",
            ascending=False
        )

    )


    season_counts[
        "percentage"
    ] = (

        season_counts["records"]
        /
        len(df)
        *
        100

    )


    print(
        season_counts.to_string(
            index=False
        )
    )


    print(
        "\nUnique season labels:"
    )


    for season in (

        df["season"]
        .dropna()
        .unique()

    ):

        print(
            "  -",
            repr(season)
        )


    season_counts.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "season_distribution.csv"
        ),

        index=False

    )


# ============================================================
# TOTAL-SEASON INVESTIGATION
# ============================================================

print("\n" + "-" * 80)

print(
    "8. 'TOTAL' SEASON INVESTIGATION"
)

print("-" * 80)


if "season" in df.columns:

    total_rows = df[
        df["season"]
        .astype(str)
        .str.strip()
        .str.lower()
        == "total"
    ].copy()


    print(
        "\nRows labelled 'Total':",
        len(total_rows)
    )


    if len(total_rows) > 0:

        print(
            "\nTotal rows by year:"
        )


        print(

            total_rows
            .groupby(
                "year_start"
            )
            .size()
            .to_string()

        )


        print(
            "\nTotal rows by district:"
        )


        total_districts = (

            total_rows
            .groupby(
                "district"
            )
            .size()
            .reset_index(
                name="records"
            )
            .sort_values(
                "records",
                ascending=False
            )

        )


        print(

            total_districts
            .to_string(
                index=False
            )

        )


        total_rows.to_csv(

            os.path.join(
                OUTPUT_DIR,
                "total_season_rows.csv"
            ),

            index=False

        )


        print(
            "\nWARNING:"
        )


        print(

            "The 'Total' rows have been isolated "
            "for further investigation."

        )


        print(

            "They should NOT automatically be removed "
            "or automatically retained."

        )


        print(

            "Their relationship with seasonal observations "
            "must be established before final modelling."

        )


    else:

        print(
            "\nNo 'Total' season records detected."
        )


# ============================================================
# TARGET ANALYSIS
# ============================================================

print("\n" + "-" * 80)

print(
    "9. RICE-YIELD TARGET ANALYSIS"
)

print("-" * 80)


if "yield" not in df.columns:

    raise ValueError(
        "Target column 'yield' not found."
    )


df["yield"] = pd.to_numeric(

    df["yield"],

    errors="coerce"

)


yield_series = df[
    "yield"
].dropna()


target_statistics = pd.DataFrame({

    "Metric": [

        "Count",

        "Mean",

        "Standard Deviation",

        "Minimum",

        "25th Percentile",

        "Median",

        "75th Percentile",

        "Maximum",

        "Zero Count"

    ],

    "Value": [

        len(yield_series),

        yield_series.mean(),

        yield_series.std(),

        yield_series.min(),

        yield_series.quantile(0.25),

        yield_series.median(),

        yield_series.quantile(0.75),

        yield_series.max(),

        (yield_series == 0).sum()

    ]

})


print(
    target_statistics.to_string(
        index=False
    )
)


target_statistics.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "target_statistics.csv"
    ),

    index=False

)


# ============================================================
# TARGET OUTLIERS
# ============================================================

print("\n" + "-" * 80)

print(
    "10. TARGET OUTLIER ANALYSIS"
)

print("-" * 80)


q1 = yield_series.quantile(
    0.25
)


q3 = yield_series.quantile(
    0.75
)


iqr = q3 - q1


lower_bound = (

    q1
    -
    1.5 * iqr

)


upper_bound = (

    q3
    +
    1.5 * iqr

)


outliers = df[

    (
        df["yield"]
        <
        lower_bound
    )

    |

    (
        df["yield"]
        >
        upper_bound
    )

].copy()


print(
    f"IQR lower bound: {lower_bound:.4f}"
)


print(
    f"IQR upper bound: {upper_bound:.4f}"
)


print(
    f"Potential statistical outliers: {len(outliers)}"
)


if len(outliers):

    print(
        "\nLargest yields:"
    )


    print(

        outliers
        .sort_values(
            "yield",
            ascending=False
        )
        [
            [
                "district",
                "year",
                "season",
                "yield"
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )

    )


outliers.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "target_outliers.csv"
    ),

    index=False

)


# ============================================================
# TARGET BY SEASON
# ============================================================

if "season" in df.columns:

    print("\nYield statistics by season:")


    season_yield = (

        df
        .groupby(
            "season",
            dropna=False
        )["yield"]

        .agg(

            count="count",

            mean="mean",

            std="std",

            minimum="min",

            median="median",

            maximum="max"

        )

        .reset_index()

    )


    print(

        season_yield.to_string(
            index=False
        )

    )


    season_yield.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "yield_by_season.csv"
        ),

        index=False

    )


# ============================================================
# TARGET BY YEAR
# ============================================================

print("\nYield statistics by year:")


year_yield = (

    df
    .groupby(
        "year_start"
    )["yield"]

    .agg(

        count="count",

        mean="mean",

        std="std",

        minimum="min",

        median="median",

        maximum="max"

    )

    .reset_index()

)


print(

    year_yield.to_string(
        index=False
    )

)


year_yield.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "yield_by_year.csv"
    ),

    index=False

)


# ============================================================
# SOIL CONSISTENCY
# ============================================================

print("\n" + "-" * 80)

print(
    "11. SOIL FEATURE CONSISTENCY"
)

print("-" * 80)


soil_columns = [

    "nitrogen",

    "phosphorus",

    "potassium",

    "ph"

]


soil_available = [

    column

    for column in soil_columns

    if column in df.columns

]


soil_summary = []


for column in soil_available:

    numeric_values = pd.to_numeric(

        df[column],

        errors="coerce"

    )


    soil_summary.append({

        "Variable":
            column,

        "Unique_Values":
            numeric_values.nunique(),

        "Mean":
            numeric_values.mean(),

        "Std":
            numeric_values.std(),

        "Minimum":
            numeric_values.min(),

        "Median":
            numeric_values.median(),

        "Maximum":
            numeric_values.max(),

        "Missing":
            numeric_values.isna().sum()

    })


soil_summary = pd.DataFrame(
    soil_summary
)


print(
    soil_summary.to_string(
        index=False
    )
)


soil_summary.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "soil_consistency.csv"
    ),

    index=False

)


# ============================================================
# SOIL VARIATION BY DISTRICT
# ============================================================

if (
    "district" in df.columns
    and
    len(soil_available) > 0
):

    print(
        "\nUnique soil profiles per district:"
    )


    soil_district = (

        df
        .groupby(
            "district"
        )[soil_available]

        .nunique()

    )


    print(
        soil_district.to_string()
    )


    soil_district.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "soil_profiles_by_district.csv"
        )

    )


# ============================================================
# WEATHER AUDIT
# ============================================================

print("\n" + "-" * 80)

print(
    "12. WEATHER FEATURE AUDIT"
)

print("-" * 80)


weather_columns = [

    "mean_temperature_c",

    "max_temperature_c",

    "min_temperature_c",

    "mean_humidity_pct",

    "total_rainfall_mm",

    "mean_rainfall_mm_day",

    "rainy_days",

    "mean_solar_radiation",

    "mean_wind_speed_ms",

    "mean_dew_point_c"

]


weather_available = [

    column

    for column in weather_columns

    if column in df.columns

]


weather_summary = []


for column in weather_available:

    values = pd.to_numeric(

        df[column],

        errors="coerce"

    )


    weather_summary.append({

        "Variable":
            column,

        "Unique_Values":
            values.nunique(),

        "Mean":
            values.mean(),

        "Std":
            values.std(),

        "Minimum":
            values.min(),

        "Median":
            values.median(),

        "Maximum":
            values.max(),

        "Missing":
            values.isna().sum()

    })


weather_summary = pd.DataFrame(
    weather_summary
)


print(

    weather_summary.to_string(
        index=False
    )

)


weather_summary.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "weather_summary.csv"
    ),

    index=False

)


# ============================================================
# FEATURE-TARGET CORRELATION
# ============================================================

print("\n" + "-" * 80)

print(
    "13. FEATURE-TARGET CORRELATION"
)

print("-" * 80)


numeric_df = (

    df
    .select_dtypes(
        include=np.number
    )

)


if "yield" in numeric_df.columns:

    correlations = (

        numeric_df
        .corr(
            method="pearson"
        )["yield"]

        .drop(
            "yield"
        )

        .sort_values(
            ascending=False
        )

    )


    correlation_table = (

        correlations
        .reset_index()

    )


    correlation_table.columns = [

        "Feature",

        "Pearson_Correlation"

    ]


    print(

        correlation_table.to_string(
            index=False
        )

    )


    correlation_table.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "feature_target_correlations.csv"
        ),

        index=False

    )


# ============================================================
# POTENTIAL LEAKAGE AUDIT
# ============================================================

print("\n" + "-" * 80)

print(
    "14. POTENTIAL FEATURE-LEAKAGE AUDIT"
)

print("-" * 80)


leakage_records = []


def leakage_record(
    feature,
    risk,
    reason
):

    leakage_records.append({

        "Feature":
            feature,

        "Risk_Level":
            risk,

        "Reason":
            reason

    })


# ------------------------------------------------------------
# TARGET
# ------------------------------------------------------------

leakage_record(

    "yield",

    "CRITICAL",

    "This is the prediction target and must never be included "
    "as an input feature."

)


# ------------------------------------------------------------
# YEAR
# ------------------------------------------------------------

if "year_start" in df.columns:

    leakage_record(

        "year_start",

        "MODERATE",

        "Year is legitimate only if the prediction scenario "
        "knows the agricultural year in advance. It may also "
        "capture long-term trends and should be tested separately."

    )


# ------------------------------------------------------------
# AREA
# ------------------------------------------------------------

if "area" in df.columns:

    leakage_record(

        "area",

        "MODERATE",

        "Area is a valid agricultural predictor only if known "
        "before yield realization. Its temporal availability "
        "should be documented."

    )


# ------------------------------------------------------------
# SOIL
# ------------------------------------------------------------

for column in soil_available:

    leakage_record(

        column,

        "LOW_TO_MODERATE",

        "Soil properties can be valid predictors if measurements "
        "are available before the yield prediction period. "
        "Static district-level profiles should be explicitly documented."

    )


# ------------------------------------------------------------
# WEATHER
# ------------------------------------------------------------

for column in weather_available:

    leakage_record(

        column,

        "HIGH_IF_POST_HARVEST",

        "Weather variables are valid predictors only when their "
        "aggregation window corresponds to information available "
        "at prediction time. Using complete season weather after "
        "harvest would constitute target-time leakage for an "
        "early-season prediction system."

    )


# ------------------------------------------------------------
# DISTRICT
# ------------------------------------------------------------

if "district" in df.columns:

    leakage_record(

        "district",

        "LOW",

        "District is a geographic categorical predictor."

    )


# ------------------------------------------------------------
# SEASON
# ------------------------------------------------------------

if "season" in df.columns:

    leakage_record(

        "season",

        "LOW",

        "Season is a categorical agricultural predictor."

    )


leakage_df = pd.DataFrame(
    leakage_records
)


print(

    leakage_df.to_string(
        index=False
    )

)


leakage_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "leakage_audit.csv"
    ),

    index=False

)


# ============================================================
# TRAIN / TEST AUDIT
# ============================================================

print("\n" + "-" * 80)

print(
    "15. TRAIN / TEST TEMPORAL AUDIT"
)

print("-" * 80)


train = df[
    df["year_start"]
    <=
    TRAIN_END_YEAR
].copy()


test = df[
    df["year_start"]
    >=
    TEST_START_YEAR
].copy()


train_test_summary = pd.DataFrame({

    "Dataset": [

        "Training",

        "Testing",

        "Entire"

    ],

    "Rows": [

        len(train),

        len(test),

        len(df)

    ],

    "Minimum_Year": [

        train["year_start"].min(),

        test["year_start"].min(),

        df["year_start"].min()

    ],

    "Maximum_Year": [

        train["year_start"].max(),

        test["year_start"].max(),

        df["year_start"].max()

    ],

    "Mean_Yield": [

        train["yield"].mean(),

        test["yield"].mean(),

        df["yield"].mean()

    ],

    "Std_Yield": [

        train["yield"].std(),

        test["yield"].std(),

        df["yield"].std()

    ]

})


print(

    train_test_summary.to_string(
        index=False
    )

)


train_test_summary.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "train_test_audit.csv"
    ),

    index=False

)


# ============================================================
# DISTRICT OVERLAP BETWEEN TRAIN AND TEST
# ============================================================

if "district" in df.columns:

    train_districts = set(

        train[
            "district"
        ]
        .dropna()
        .unique()

    )


    test_districts = set(

        test[
            "district"
        ]
        .dropna()
        .unique()

    )


    overlap = (

        train_districts
        &
        test_districts

    )


    train_only = (

        train_districts
        -
        test_districts

    )


    test_only = (

        test_districts
        -
        train_districts

    )


    print("\nDistrict overlap:")


    print(
        "Training districts:",
        len(train_districts)
    )


    print(
        "Testing districts:",
        len(test_districts)
    )


    print(
        "Shared districts:",
        len(overlap)
    )


    print(
        "Training-only districts:",
        len(train_only)
    )


    print(
        "Testing-only districts:",
        len(test_only)
    )


# ============================================================
# DISTRICT-YEAR-SEASON COMPLETENESS
# ============================================================

print("\n" + "-" * 80)

print(
    "16. DISTRICT-YEAR-SEASON STRUCTURE"
)

print("-" * 80)


required_structure_columns = [

    "district",

    "year_start",

    "season"

]


if all(

    column in df.columns

    for column
    in required_structure_columns

):


    structure = (

        df
        .groupby(
            required_structure_columns
        )
        .size()
        .reset_index(
            name="records"
        )

    )


    print(
        "\nRows per district-year-season combination:"
    )


    print(

        structure[
            "records"
        ]
        .value_counts()
        .sort_index()
        .to_string()

    )


    structure.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "district_year_season_structure.csv"
        ),

        index=False

    )


# ============================================================
# AREA AUDIT
# ============================================================

print("\n" + "-" * 80)

print(
    "17. AREA FEATURE AUDIT"
)

print("-" * 80)


if "area" in df.columns:

    area = pd.to_numeric(

        df["area"],

        errors="coerce"

    )


    print(
        "Area missing:",
        area.isna().sum()
    )


    print(
        "Area <= 0:",
        (area <= 0).sum()
    )


    print(
        "Area statistics:"
    )


    print(

        area.describe().to_string()

    )


# ============================================================
# SOIL-YEAR STABILITY
# ============================================================

print("\n" + "-" * 80)

print(
    "18. SOIL TEMPORAL STABILITY"
)

print("-" * 80)


if (

    "district" in df.columns

    and

    "year_start" in df.columns

    and

    len(soil_available) > 0

):


    soil_temporal = (

        df
        .groupby(
            [
                "district",
                "year_start"
            ]
        )[soil_available]

        .mean()

        .reset_index()

    )


    # Calculate within-district temporal standard deviation.

    temporal_variation = (

        soil_temporal
        .groupby(
            "district"
        )[soil_available]

        .std()

    )


    print(

        "\nMean within-district temporal soil variation:"
    )


    print(

        temporal_variation
        .mean()
        .to_string()

    )


    temporal_variation.to_csv(

        os.path.join(
            OUTPUT_DIR,
            "soil_temporal_variation.csv"
        )

    )


# ============================================================
# DATASET SUMMARY
# ============================================================

print("\n" + "-" * 80)

print(
    "19. FINAL AUDIT SUMMARY"
)

print("-" * 80)


summary = {

    "Rows":
        len(df),

    "Columns":
        len(df.columns),

    "Unique_Districts":
        df["district"].nunique()
        if "district" in df.columns
        else np.nan,

    "Unique_Seasons":
        df["season"].nunique()
        if "season" in df.columns
        else np.nan,

    "Minimum_Year":
        df["year_start"].min(),

    "Maximum_Year":
        df["year_start"].max(),

    "Exact_Duplicates":
        duplicate_count,

    "Missing_Cells":
        int(
            df.isna().sum().sum()
        ),

    "Training_Rows":
        len(train),

    "Testing_Rows":
        len(test),

    "Yield_Mean_t_ha":
        df["yield"].mean(),

    "Yield_STD_t_ha":
        df["yield"].std(),

    "Yield_Min_t_ha":
        df["yield"].min(),

    "Yield_Max_t_ha":
        df["yield"].max(),

    "Potential_IQR_Outliers":
        len(outliers),

    "Total_Season_Rows":
        len(total_rows)
        if "season" in df.columns
        else 0

}


summary_df = pd.DataFrame(

    [

        {

            "Metric":
                key,

            "Value":
                value

        }

        for key, value
        in summary.items()

    ]

)


print(

    summary_df.to_string(
        index=False
    )

)


summary_df.to_csv(

    os.path.join(
        OUTPUT_DIR,
        "dataset_audit_summary.csv"
    ),

    index=False

)


# ============================================================
# FINAL MESSAGE
# ============================================================

print("\n")

print("=" * 80)

print(
    "DATASET AUDIT COMPLETE"
)

print("=" * 80)


print(

    f"\nAll audit files have been saved to:\n"
    f"{OUTPUT_DIR}"

)


print("\nIMPORTANT:")


print(

    "Do not remove 'Total' rows automatically."

)


print(

    "Review total_season_rows.csv and "
    "conceptual_duplicates.csv first."

)


print(

    "After reviewing the audit, we will lock the "
    "final modelling population before hyperparameter "
    "tuning and final model selection."

)


print("\nDone.")