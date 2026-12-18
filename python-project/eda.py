"""
eda.py
------
STAGE 2: Exploratory Data Analysis (EDA).

EDA means "look at your data before you trust it". We draw a few graphs to
see patterns, and save each one as a picture in the plots/ folder.

Run it with:   python eda.py      (run data_preprocessing.py first)
"""

import os

import matplotlib
matplotlib.use("Agg")            # draw to files instead of opening windows
import matplotlib.pyplot as plt  # matplotlib: draws graphs
import pandas as pd
import seaborn as sns            # seaborn: makes matplotlib graphs prettier

CLEAN_FILE = "data/weather_clean.csv"
PLOT_FOLDER = "plots"
NUMBER_COLUMNS = ["temperature", "humidity", "pressure", "wind_speed", "rainfall"]

sns.set_theme(style="whitegrid")


def save_plot(name):
    """Save the current graph as a PNG picture and close it."""
    path = os.path.join(PLOT_FOLDER, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Saved {path}")


def run_eda():
    os.makedirs(PLOT_FOLDER, exist_ok=True)
    df = pd.read_csv(CLEAN_FILE, parse_dates=["date"])

    # --- A quick summary in numbers -------------------------------------
    print("Shape (rows, columns):", df.shape)
    print("\nSummary of the number columns:")
    print(df[NUMBER_COLUMNS].describe().round(2).to_string())
    print("\nHow many days of each condition:")
    print(df["condition"].value_counts().to_string())

    # --- Graph 1: temperature over time ---------------------------------
    # Shows the yearly up-and-down pattern (summer and winter).
    plt.figure(figsize=(12, 4))
    plt.plot(df["date"], df["temperature"], linewidth=0.7, color="tomato")
    plt.title("Daily average temperature over time")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    save_plot("01_temperature_over_time.png")

    # --- Graph 2: the average of each month -----------------------------
    df["month"] = df["date"].dt.month
    monthly = df.groupby("month")[["temperature", "humidity", "rainfall"]].mean()
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    monthly["temperature"].plot(kind="bar", ax=axes[0], color="tomato", title="Average temperature (°C)")
    monthly["humidity"].plot(kind="bar", ax=axes[1], color="steelblue", title="Average humidity (%)")
    monthly["rainfall"].plot(kind="bar", ax=axes[2], color="seagreen", title="Average daily rainfall (mm)")
    save_plot("02_monthly_averages.png")

    # --- Graph 3: how the values are spread out (histograms) ------------
    df[NUMBER_COLUMNS].hist(bins=30, figsize=(12, 7), color="slateblue")
    plt.suptitle("How often each value happens")
    save_plot("03_histograms.png")

    # --- Graph 4: correlation heatmap -----------------------------------
    # Correlation is a number from -1 to +1.
    #   +1 = two things rise together, -1 = one rises as the other falls,
    #    0 = no straight-line link.
    plt.figure(figsize=(7, 5))
    sns.heatmap(df[NUMBER_COLUMNS].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("How strongly the measurements move together")
    save_plot("04_correlation_heatmap.png")

    # --- Graph 5: count of each weather condition -----------------------
    plt.figure(figsize=(7, 4))
    sns.countplot(x="condition", data=df, order=df["condition"].value_counts().index, color="goldenrod")
    plt.title("Number of days for each weather condition")
    save_plot("05_condition_counts.png")

    # --- Graph 6: does today's temperature tell us about tomorrow's? ----
    plt.figure(figsize=(5, 5))
    plt.scatter(df["temperature"], df["temperature_tomorrow"], s=4, alpha=0.4)
    plt.title("Today's temperature vs tomorrow's")
    plt.xlabel("Today (°C)")
    plt.ylabel("Tomorrow (°C)")
    save_plot("06_today_vs_tomorrow.png")

    print("\nDone. Open the plots/ folder to see the pictures.")


if __name__ == "__main__":
    run_eda()
