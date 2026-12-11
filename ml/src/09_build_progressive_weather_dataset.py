# =============================================================================
# AGRISENSE — BUILD PROGRESSIVE WEATHER DATASET
# =============================================================================
#
# Uses the EXISTING project datasets.
#
# Agricultural dataset:
#   data/modelling/locked/rice_yield_no_total_positive.csv
#
# NASA dataset:
#   data/processed/weather/nasa_power_daily_combined.csv
#
# Output:
#   data/modelling/progressive/rice_yield_progressive_weather.csv
#
# IMPORTANT:
#   This script does NOT assume the agricultural dataset uses
#   "yield_t_ha". It uses the actual "yield" column.
#
# =============================================================================

import os
import re
import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

YIELD_DATA = (
    "data/modelling/locked/"
    "rice_yield_no_total_positive.csv"
)

WEATHER_DATA = (
    "data/processed/weather/"
    "nasa_power_daily_combined.csv"
)

OUTPUT_DIR = (
    "data/modelling/progressive"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "rice_yield_progressive_weather.csv"
)


# =============================================================================
# HELPERS
# =============================================================================

def clean_column_name(column):

    return (
        str(column)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
    )


def numeric_series(series):

    """
    Robust numeric conversion.

    Handles:
        3.52
        "3.52"
        "3.52 t/ha"
        "3,520"
        "3,520 kg/ha"

    without changing already numeric values.
    """

    if pd.api.types.is_numeric_dtype(series):

        return pd.to_numeric(
            series,
            errors="coerce"
        )

    text = (
        series
        .astype(str)
        .str.strip()
        .str.replace(
            ",",
            "",
            regex=False
        )
    )

    extracted = (
        text
        .str.extract(
            r"([-+]?\d*\.?\d+)",
            expand=False
        )
    )

    return pd.to_numeric(
        extracted,
        errors="coerce"
    )


def normalize_district(name):

    if pd.isna(name):

        return np.nan

    name = (
        str(name)
        .strip()
        .upper()
        .replace("_", " ")
        .replace("-", " ")
    )

    aliases = {

        "TRICHY":
            "TIRUCHIRAPPALLI",

        "TIRUCHIRAPALLI":
            "TIRUCHIRAPPALLI",

        "TIRUCHIRAPPALLY":
            "TIRUCHIRAPPALLI",

        "KANYAKUMARI":
            "KANNIYAKUMARI",

        "VILLUPURAM":
            "VILUPPURAM",

        "TUTICORIN":
            "THOOTHUKKUDI",

        "TOOTHUKUDI":
            "THOOTHUKKUDI",

        "THOOTHUKUDI":
            "THOOTHUKKUDI",

        "THE NILGIRIS":
            "NILGIRIS",

        "NILGIRI":
            "NILGIRIS"
    }

    return aliases.get(
        name,
        name
    )


def normalize_season(value):

    if pd.isna(value):

        return np.nan

    text = (
        str(value)
        .strip()
        .upper()
    )

    aliases = {

        "KHARIF":
            "Kharif",

        "WINTER":
            "Winter",

        "SUMMER":
            "Summer",

        "AUTUMN":
            "Autumn",

        "WHOLE YEAR":
            "Whole Year",

        "WHOLE_YEAR":
            "Whole Year",

        "TOTAL":
            "Total"
    }

    return aliases.get(
        text,
        str(value).strip()
    )


# =============================================================================
# LOAD AGRICULTURAL DATA
# =============================================================================

print("=" * 80)
print("AGRISENSE — PROGRESSIVE WEATHER DATASET BUILDER")
print("=" * 80)

print("\nLoading agricultural dataset...")

yield_df = pd.read_csv(
    YIELD_DATA
)

print(
    f"Rows loaded: {len(yield_df):,}"
)


# =============================================================================
# CLEAN COLUMN NAMES
# =============================================================================

yield_df.columns = [
    clean_column_name(c)
    for c in yield_df.columns
]


print("\nAgricultural dataset columns:")

for column in yield_df.columns:

    print(
        f"  - {column}"
    )


# =============================================================================
# REQUIRED COLUMNS
# =============================================================================

required = [
    "district",
    "year",
    "season",
    "yield"
]

missing = [
    c for c in required
    if c not in yield_df.columns
]

if missing:

    raise ValueError(
        "\nMissing required columns:\n"
        +
        "\n".join(
            f"  - {c}"
            for c in missing
        )
    )


# =============================================================================
# STANDARDIZE AGRICULTURAL FIELDS
# =============================================================================

yield_df["district"] = (
    yield_df["district"]
    .map(normalize_district)
)

yield_df["year"] = numeric_series(
    yield_df["year"]
)

yield_df["season"] = (
    yield_df["season"]
    .map(normalize_season)
)

yield_df["yield"] = numeric_series(
    yield_df["yield"]
)


if "area" in yield_df.columns:

    yield_df["area"] = numeric_series(
        yield_df["area"]
    )


# =============================================================================
# DIAGNOSTIC COUNTS
# =============================================================================

print("\n" + "-" * 80)
print("AGRICULTURAL DATA VALIDITY CHECK")
print("-" * 80)

for column in [
    "district",
    "year",
    "season",
    "yield"
]:

    print(
        f"{column:<12} "
        f"valid = "
        f"{yield_df[column].notna().sum():,}"
        f" / "
        f"{len(yield_df):,}"
    )


# =============================================================================
# SHOW SAMPLE
# =============================================================================

print("\nAgricultural sample:")

print(
    yield_df[
        [
            "district",
            "year",
            "season",
            "yield"
        ]
    ]
    .head(10)
    .to_string(
        index=False
    )
)


# =============================================================================
# DO NOT DROP EVERYTHING
# =============================================================================
#
# Only remove rows that genuinely lack the four required fields.
#
# =============================================================================

before = len(
    yield_df
)

valid_mask = (
    yield_df["district"].notna()
    &
    yield_df["year"].notna()
    &
    yield_df["season"].notna()
    &
    yield_df["yield"].notna()
)

yield_df = yield_df[
    valid_mask
].copy()

removed = (
    before
    -
    len(yield_df)
)

print(
    f"\nRemoved genuinely invalid rows: "
    f"{removed:,}"
)


yield_df["year"] = (
    yield_df["year"]
    .astype(int)
)


# =============================================================================
# YIELD RANGE CHECK
# =============================================================================

print("\nYield statistics:")

print(
    yield_df["yield"]
    .describe()
    .to_string()
)


# =============================================================================
# LOAD NASA DATA
# =============================================================================

print("\n" + "-" * 80)
print("LOADING MERGED NASA POWER DATA")
print("-" * 80)

weather = pd.read_csv(
    WEATHER_DATA
)

print(
    f"NASA daily rows: "
    f"{len(weather):,}"
)


weather.columns = [
    clean_column_name(c)
    for c in weather.columns
]


weather["district"] = (
    weather["district"]
    .map(normalize_district)
)

weather["date"] = pd.to_datetime(
    weather["date"],
    errors="coerce"
)


# =============================================================================
# NASA VARIABLES
# =============================================================================

NASA_VARIABLES = [

    "t2m",
    "rh2m",
    "prectotcorr",
    "allsky_sfc_sw_dwn",
    "ws2m",
    "t2mdew"
]


missing_weather = [
    c for c in NASA_VARIABLES
    if c not in weather.columns
]

if missing_weather:

    raise ValueError(
        "NASA dataset missing columns: "
        +
        str(missing_weather)
    )


for column in NASA_VARIABLES:

    weather[column] = numeric_series(
        weather[column]
    )


# =============================================================================
# NASA DATE RANGE
# =============================================================================

print(
    f"NASA date range: "
    f"{weather['date'].min().date()} "
    f"to "
    f"{weather['date'].max().date()}"
)

print(
    f"NASA districts: "
    f"{weather['district'].nunique()}"
)


# =============================================================================
# SEASON WINDOWS
# =============================================================================
#
# These are explicit project assumptions.
#
# We can adjust them after checking the APY season definitions.
#
# =============================================================================

SEASON_WINDOWS = {

    "Kharif": {

        "start_month": 6,
        "start_day": 1,

        "end_month": 10,
        "end_day": 31
    },

    "Winter": {

        "start_month": 11,
        "start_day": 1,

        "end_month": 2,
        "end_day": 28
    },

    "Summer": {

        "start_month": 3,
        "start_day": 1,

        "end_month": 5,
        "end_day": 31
    },

    "Autumn": {

        "start_month": 9,
        "start_day": 1,

        "end_month": 11,
        "end_day": 30
    }
}


def get_season_dates(
    year,
    season
):

    if season not in SEASON_WINDOWS:

        return None

    cfg = SEASON_WINDOWS[
        season
    ]

    start_year = int(
        year
    )

    end_year = int(
        year
    )

    # Cross-year season
    if (
        cfg["end_month"]
        <
        cfg["start_month"]
    ):

        end_year += 1

    start = pd.Timestamp(
        year=start_year,
        month=cfg["start_month"],
        day=cfg["start_day"]
    )

    try:

        end = pd.Timestamp(
            year=end_year,
            month=cfg["end_month"],
            day=cfg["end_day"]
        )

    except ValueError:

        end = pd.Timestamp(
            year=end_year,
            month=cfg["end_month"],
            day=28
        )

    return start, end


# =============================================================================
# WEATHER AGGREGATION
# =============================================================================

def aggregate_weather(
    daily,
    fraction
):

    daily = (
        daily
        .sort_values("date")
        .reset_index(drop=True)
    )

    if daily.empty:

        return {}

    n = len(
        daily
    )

    cutoff = int(
        np.ceil(
            n * fraction
        )
    )

    cutoff = max(
        cutoff,
        1
    )

    observed = daily.iloc[
        :cutoff
    ]

    suffix = (
        f"{int(fraction * 100)}pct"
    )

    return {

        f"weather_days_{suffix}":
            len(observed),

        f"temperature_mean_c_{suffix}":
            observed["t2m"].mean(),

        f"temperature_max_c_{suffix}":
            observed["t2m"].max(),

        f"temperature_min_c_{suffix}":
            observed["t2m"].min(),

        f"humidity_mean_pct_{suffix}":
            observed["rh2m"].mean(),

        f"rainfall_total_mm_{suffix}":
            observed["prectotcorr"].sum(),

        f"rainfall_mean_mm_day_{suffix}":
            observed["prectotcorr"].mean(),

        f"solar_mean_mj_m2_day_{suffix}":
            observed["allsky_sfc_sw_dwn"].mean(),

        f"wind_mean_ms_{suffix}":
            observed["ws2m"].mean(),

        f"dew_point_mean_c_{suffix}":
            observed["t2mdew"].mean()
    }


# =============================================================================
# BUILD PROGRESSIVE DATASET
# =============================================================================

records = []

status_counter = {}


for index, row in yield_df.iterrows():

    base = row.to_dict()

    district = row[
        "district"
    ]

    year = int(
        row["year"]
    )

    season = row[
        "season"
    ]


    # -------------------------------------------------------------------------
    # TOTAL RECORDS
    # -------------------------------------------------------------------------

    if str(season).lower() == "total":

        base[
            "progressive_weather_status"
        ] = "excluded_total"

        records.append(
            base
        )

        continue


    # -------------------------------------------------------------------------
    # WHOLE YEAR
    # -------------------------------------------------------------------------

    if str(season).lower() == "whole year":

        start = pd.Timestamp(
            year=year,
            month=1,
            day=1
        )

        end = pd.Timestamp(
            year=year,
            month=12,
            day=31
        )


    # -------------------------------------------------------------------------
    # NORMAL SEASON
    # -------------------------------------------------------------------------

    else:

        dates = get_season_dates(
            year,
            season
        )

        if dates is None:

            base[
                "progressive_weather_status"
            ] = "unsupported_season"

            records.append(
                base
            )

            continue

        start, end = dates


    # -------------------------------------------------------------------------
    # MATCH NASA DAILY DATA
    # -------------------------------------------------------------------------

    subset = weather[
        (weather["district"] == district)
        &
        (weather["date"] >= start)
        &
        (weather["date"] <= end)
    ].copy()


    # -------------------------------------------------------------------------
    # NO MATCH
    # -------------------------------------------------------------------------

    if subset.empty:

        base[
            "progressive_weather_status"
        ] = "no_weather_match"

        base[
            "weather_start_date"
        ] = start

        base[
            "weather_end_date"
        ] = end

        records.append(
            base
        )

        continue


    # -------------------------------------------------------------------------
    # SUCCESSFUL MATCH
    # -------------------------------------------------------------------------

    base[
        "progressive_weather_status"
    ] = "matched"

    base[
        "weather_start_date"
    ] = start

    base[
        "weather_end_date"
    ] = end

    base[
        "weather_days_available"
    ] = len(
        subset
    )


    # -------------------------------------------------------------------------
    # PROGRESSIVE WINDOWS
    # -------------------------------------------------------------------------

    for fraction in [

        0.25,
        0.50,
        0.75,
        1.00

    ]:

        values = aggregate_weather(
            subset,
            fraction
        )

        base.update(
            values
        )


    records.append(
        base
    )


# =============================================================================
# CREATE DATAFRAME
# =============================================================================

progressive = pd.DataFrame(
    records
)


# =============================================================================
# SAVE
# =============================================================================

progressive.to_csv(
    OUTPUT_FILE,
    index=False
)


# =============================================================================
# FINAL SUMMARY
# =============================================================================

print("\n" + "=" * 80)
print("PROGRESSIVE WEATHER DATASET COMPLETE")
print("=" * 80)

print(
    f"Input agricultural records : "
    f"{len(yield_df):,}"
)

print(
    f"Output records              : "
    f"{len(progressive):,}"
)


print("\nSTATUS:")

if (
    not progressive.empty
    and
    "progressive_weather_status"
    in progressive.columns
):

    print(
        progressive[
            "progressive_weather_status"
        ]
        .value_counts(
            dropna=False
        )
    )


# =============================================================================
# MATCHED SUMMARY
# =============================================================================

if (
    not progressive.empty
    and
    "progressive_weather_status"
    in progressive.columns
):

    matched = progressive[
        progressive[
            "progressive_weather_status"
        ]
        ==
        "matched"
    ].copy()

else:

    matched = pd.DataFrame()


if not matched.empty:

    print("\n" + "-" * 80)
    print("SUCCESSFUL NASA MATCHES")
    print("-" * 80)

    print(
        f"Matched records : "
        f"{len(matched):,}"
    )

    print(
        f"Districts       : "
        f"{matched['district'].nunique()}"
    )

    print(
        f"Years           : "
        f"{matched['year'].min()}–"
        f"{matched['year'].max()}"
    )

    print("\nMatched records by year:")

    print(
        matched[
            "year"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )


print(
    f"\nSaved:\n{OUTPUT_FILE}"
)