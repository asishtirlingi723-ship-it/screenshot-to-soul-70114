"""
data_preprocessing.py
---------------------
STAGE 1: Clean the raw weather data and get it ready for Machine Learning.

What this file does, in plain words:
  1. Loads data/weather.csv into a table.
  2. Fixes problems: missing days, missing values, impossible values.
  3. Adds helpful new columns (called "features").
  4. Adds the answers we want the model to learn (called "targets"),
     which are TOMORROW's weather values.
  5. Saves the result as data/weather_clean.csv.

Run it with:   python data_preprocessing.py
"""

import numpy as np   # numpy: fast maths on lists of numbers
import pandas as pd  # pandas: works with tables of data

RAW_FILE = "data/weather.csv"
CLEAN_FILE = "data/weather_clean.csv"

# The columns that hold numbers.
NUMBER_COLUMNS = ["temperature", "humidity", "pressure", "wind_speed", "rainfall"]

# Sensible limits for each measurement. Anything outside is a mistake.
# Example: humidity is a percentage, so 140% cannot be real.
VALID_RANGES = {
    "temperature": (-60, 60),    # degrees Celsius
    "humidity": (0, 100),        # percent
    "pressure": (500, 1100),     # hPa
    "wind_speed": (0, 200),      # km/h
    "rainfall": (0, 1000),       # mm in one day
}

# A day counts as a "rain day" if it gets at least this much rain.
RAIN_DAY_MM = 1.0

# FEATURES = the clues we give the model (all known TODAY).
FEATURES = [
    "temperature", "humidity", "pressure", "wind_speed", "rainfall",
    "season_sin", "season_cos",
]

# TARGETS = what we want the model to guess (all about TOMORROW).
REGRESSION_TARGETS = {
    "temperature": "temperature_tomorrow",
    "humidity": "humidity_tomorrow",
    "wind_speed": "wind_speed_tomorrow",
}
CLASSIFICATION_TARGETS = {
    "rain": "rain_tomorrow",
    "condition": "condition_tomorrow",
}


def load_data(path=RAW_FILE):
    """Read the CSV file into a pandas table (called a DataFrame)."""
    df = pd.read_csv(path)
    # Turn the text "2024-06-15" into a real date that Python understands.
    df["date"] = pd.to_datetime(df["date"])
    return df


def clean_data(df):
    """Fix missing days, missing values and impossible values."""
    # Sort oldest -> newest. Order matters a lot for weather data.
    df = df.sort_values("date")

    # If the same date appears twice, keep only the first copy.
    df = df.drop_duplicates(subset="date")

    # Make sure EVERY calendar day exists. A skipped day becomes an empty row.
    df = df.set_index("date").asfreq("D")

    # Replace impossible values with "missing" (NaN = Not a Number).
    for column, (lowest, highest) in VALID_RANGES.items():
        is_wrong = (df[column] < lowest) | (df[column] > highest)
        df.loc[is_wrong, column] = np.nan

    # Count the problems so we can report them honestly.
    missing_before = int(df[NUMBER_COLUMNS + ["condition"]].isna().sum().sum())

    # Fill missing numbers by drawing a straight line between the
    # neighbouring days. Example: 30, ?, 34  ->  30, 32, 34.
    df[NUMBER_COLUMNS] = df[NUMBER_COLUMNS].interpolate(limit_direction="both")

    # Fill a missing condition with the previous day's condition.
    df["condition"] = df["condition"].ffill().bfill()

    print(f"Missing or wrong values found and fixed: {missing_before}")
    return df.reset_index()


def season_features(day_of_year):
    """
    Turn the day of the year (1 to 366) into two numbers that describe
    the season.

    Why? 31 December (day 365) and 1 January (day 1) are neighbours, but the
    numbers 365 and 1 look far apart. Placing the days around a circle fixes
    this, and sin/cos are simply the two coordinates of a point on a circle.
    """
    angle = 2 * np.pi * day_of_year / 365.25
    return np.sin(angle), np.cos(angle)


def add_features(df):
    """Add the season columns."""
    day_of_year = df["date"].dt.dayofyear
    df["season_sin"], df["season_cos"] = season_features(day_of_year)
    return df


def add_targets(df):
    """
    Add tomorrow's values next to today's values.

    shift(-1) moves a column up by one row, so each row now also holds the
    NEXT day's value. That next-day value is the answer the model must learn.
    """
    df["temperature_tomorrow"] = df["temperature"].shift(-1)
    df["humidity_tomorrow"] = df["humidity"].shift(-1)
    df["wind_speed_tomorrow"] = df["wind_speed"].shift(-1)
    df["condition_tomorrow"] = df["condition"].shift(-1)

    # Rain tomorrow: "Rain" if tomorrow gets at least 1 mm, otherwise "No rain".
    rainfall_tomorrow = df["rainfall"].shift(-1)
    df["rain_tomorrow"] = np.where(rainfall_tomorrow >= RAIN_DAY_MM, "Rain", "No rain")

    # The very last day has no "tomorrow" in our data, so we remove it.
    df = df.iloc[:-1].copy()
    return df


def prepare_data():
    """Run every step and save the cleaned table."""
    df = load_data()
    print(f"Loaded {len(df)} days, from {df['date'].min().date()} to {df['date'].max().date()}")

    df = clean_data(df)
    df = add_features(df)
    df = add_targets(df)

    df.to_csv(CLEAN_FILE, index=False)
    print(f"Saved {len(df)} cleaned rows to {CLEAN_FILE}")
    print("\nFirst 5 rows:")
    print(df.head().to_string())
    return df


if __name__ == "__main__":
    prepare_data()
