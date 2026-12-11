# =============================================================================
# AGRISENSE — MERGE NASA POWER DAILY DATA
# =============================================================================
#
# INPUT:
#   data/raw/NASA_POWER_historical/
#   data/raw/NASA_POWER_TamilNadu/
#
# NASA variables:
#   YEAR
#   DOY
#   T2M
#   RH2M
#   PRECTOTCORR
#   ALLSKY_SFC_SW_DWN
#   WS2M
#   T2MDEW
#
# OUTPUT:
#   data/processed/weather/nasa_power_daily_combined.csv
#
# =============================================================================

import os
import glob
import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

HISTORICAL_DIR = (
    "data/raw/NASA_POWER_historical"
)

TAMILNADU_DIR = (
    "data/raw/NASA_POWER_TamilNadu"
)

OUTPUT_DIR = (
    "data/processed/weather"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "nasa_power_daily_combined.csv"
)

DUPLICATE_REPORT = os.path.join(
    OUTPUT_DIR,
    "nasa_duplicate_report.csv"
)


# =============================================================================
# EXPECTED NASA VARIABLES
# =============================================================================

NASA_COLUMNS = [
    "YEAR",
    "DOY",
    "T2M",
    "RH2M",
    "PRECTOTCORR",
    "ALLSKY_SFC_SW_DWN",
    "WS2M",
    "T2MDEW"
]


# =============================================================================
# DISTRICT NORMALIZATION
# =============================================================================

def normalize_district(name):

    name = str(name)

    name = os.path.splitext(
        os.path.basename(name)
    )[0]

    name = (
        name
        .strip()
        .upper()
        .replace("_", " ")
        .replace("-", " ")
    )

    # Common spelling / naming normalization
    aliases = {

        "TRICHY":
            "TIRUCHIRAPPALLI",

        "TIRUCHIRAPALLI":
            "TIRUCHIRAPPALLI",

        "TIRUCHIRAPPALLY":
            "TIRUCHIRAPPALLI",

        "COIMBATORE":
            "COIMBATORE",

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

        "TIRUNELVELI":
            "TIRUNELVELI",

        "THE NILGIRIS":
            "NILGIRIS",

        "NILGIRI":
            "NILGIRIS"
    }

    return aliases.get(
        name,
        name
    )


# =============================================================================
# READ ONE NASA FILE
# =============================================================================

def read_nasa_file(
    filepath,
    source
):

    with open(
        filepath,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        lines = f.readlines()

    header_index = None

    for i, line in enumerate(lines):

        if line.strip().startswith(
            "YEAR,DOY"
        ):

            header_index = i
            break

    if header_index is None:

        raise ValueError(
            f"NASA header not found: {filepath}"
        )

    # Read from actual data header
    data_text = "".join(
        lines[header_index:]
    )

    from io import StringIO

    df = pd.read_csv(
        StringIO(data_text)
    )

    df.columns = (
        df.columns
        .str.strip()
    )

    missing = [
        c for c in NASA_COLUMNS
        if c not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{filepath} missing columns: {missing}"
        )

    district = normalize_district(
        filepath
    )

    df = df[
        NASA_COLUMNS
    ].copy()

    df["district"] = district

    df["source"] = source

    # Numeric conversion
    for column in NASA_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # NASA DOY -> actual date
    df["date"] = (
        pd.to_datetime(
            df["YEAR"].astype("Int64").astype(str)
            + "-01-01",
            errors="coerce"
        )
        +
        pd.to_timedelta(
            df["DOY"] - 1,
            unit="D"
        )
    )

    return df


# =============================================================================
# COLLECT FILES
# =============================================================================

historical_files = sorted(
    glob.glob(
        os.path.join(
            HISTORICAL_DIR,
            "*.csv"
        )
    )
)

current_files = sorted(
    glob.glob(
        os.path.join(
            TAMILNADU_DIR,
            "*.csv"
        )
    )
)


print("=" * 80)
print("AGRISENSE — NASA POWER DATA MERGE")
print("=" * 80)

print(
    f"Historical files : {len(historical_files)}"
)

print(
    f"Tamil Nadu files : {len(current_files)}"
)


# =============================================================================
# READ ALL FILES
# =============================================================================

frames = []

errors = []


for filepath in historical_files:

    try:

        df = read_nasa_file(
            filepath,
            "historical"
        )

        frames.append(df)

    except Exception as exc:

        errors.append({
            "file": filepath,
            "source": "historical",
            "error": str(exc)
        })


for filepath in current_files:

    try:

        df = read_nasa_file(
            filepath,
            "tamilnadu"
        )

        frames.append(df)

    except Exception as exc:

        errors.append({
            "file": filepath,
            "source": "tamilnadu",
            "error": str(exc)
        })


if not frames:

    raise RuntimeError(
        "No NASA files could be loaded."
    )


weather = pd.concat(
    frames,
    ignore_index=True
)


# =============================================================================
# CLEAN INVALID NASA VALUES
# =============================================================================

weather_variables = [
    "T2M",
    "RH2M",
    "PRECTOTCORR",
    "ALLSKY_SFC_SW_DWN",
    "WS2M",
    "T2MDEW"
]

for column in weather_variables:

    weather.loc[
        weather[column] <= -900,
        column
    ] = np.nan


# =============================================================================
# REMOVE COMPLETELY INVALID ROWS
# =============================================================================

weather = weather[
    weather["district"].notna()
    &
    weather["date"].notna()
].copy()


# =============================================================================
# DUPLICATE INVESTIGATION
# =============================================================================

duplicate_key = [
    "district",
    "date"
]

duplicates = weather[
    weather.duplicated(
        duplicate_key,
        keep=False
    )
].copy()


duplicate_report_rows = []


if not duplicates.empty:

    for (
        district,
        date
    ), group in duplicates.groupby(
        duplicate_key
    ):

        sources = sorted(
            group["source"]
            .dropna()
            .unique()
            .tolist()
        )

        row = {
            "district": district,
            "date": date,
            "sources": "|".join(sources),
            "records": len(group)
        }

        for column in weather_variables:

            values = (
                pd.to_numeric(
                    group[column],
                    errors="coerce"
                )
                .dropna()
                .values
            )

            if len(values) > 1:

                row[
                    f"{column}_max_difference"
                ] = (
                    np.max(values)
                    -
                    np.min(values)
                )

            else:

                row[
                    f"{column}_max_difference"
                ] = 0.0

        duplicate_report_rows.append(
            row
        )


duplicate_report = pd.DataFrame(
    duplicate_report_rows
)

duplicate_report.to_csv(
    DUPLICATE_REPORT,
    index=False
)


# =============================================================================
# RESOLVE DUPLICATES
# =============================================================================
#
# Priority:
#   1. historical
#   2. tamilnadu
#
# This avoids double-counting the 2018–2023 overlap.
#
# =============================================================================

source_priority = {
    "historical": 0,
    "tamilnadu": 1
}

weather["source_priority"] = (
    weather["source"]
    .map(source_priority)
    .fillna(99)
)

weather = weather.sort_values(
    [
        "district",
        "date",
        "source_priority"
    ]
)

weather = weather.drop_duplicates(
    [
        "district",
        "date"
    ],
    keep="first"
)


# =============================================================================
# FINAL SORT
# =============================================================================

weather = weather.sort_values(
    [
        "district",
        "date"
    ]
).reset_index(
    drop=True
)


# =============================================================================
# SAVE
# =============================================================================

weather[
    [
        "district",
        "date",
        "YEAR",
        "DOY",
        "T2M",
        "RH2M",
        "PRECTOTCORR",
        "ALLSKY_SFC_SW_DWN",
        "WS2M",
        "T2MDEW",
        "source"
    ]
].to_csv(
    OUTPUT_FILE,
    index=False
)


# =============================================================================
# SUMMARY
# =============================================================================

print("\n" + "=" * 80)
print("NASA MERGE COMPLETE")
print("=" * 80)

print(
    f"Combined rows: {len(weather):,}"
)

print(
    f"Districts: {weather['district'].nunique()}"
)

print(
    f"Date range: "
    f"{weather['date'].min().date()} "
    f"to "
    f"{weather['date'].max().date()}"
)

print(
    f"Duplicate district-date groups: "
    f"{len(duplicate_report):,}"
)

print(
    f"Files with errors: "
    f"{len(errors)}"
)

if errors:

    print("\nFILE ERRORS:")

    for error in errors:

        print(
            error["file"],
            "->",
            error["error"]
        )

print(
    f"\nSaved:\n{OUTPUT_FILE}"
)

print(
    f"Duplicate report:\n{DUPLICATE_REPORT}"
)