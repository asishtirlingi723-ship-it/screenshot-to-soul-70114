"""
download_data.py
----------------
Downloads real historical daily weather for one city and saves it as
data/weather.csv.

The data comes from Open-Meteo's Historical Weather API (https://open-meteo.com).
It is free for non-commercial use and licensed under CC BY 4.0.

You only need to run this file if you want a different city or newer dates.
A ready-made data/weather.csv (New Delhi, 2015-2025) is already included.

Run it with:   python download_data.py
"""

import urllib.request  # built into Python: downloads things from the internet

import pandas as pd  # pandas: works with tables of data

# ---------------------------------------------------------------------------
# 1. Settings you can change
# ---------------------------------------------------------------------------
CITY_NAME = "New Delhi"
LATITUDE = 28.61       # how far north the city is
LONGITUDE = 77.21      # how far east the city is
TIMEZONE = "Asia/Kolkata"
START_DATE = "2015-01-01"
END_DATE = "2025-12-31"
OUTPUT_FILE = "data/weather.csv"


def weather_code_to_condition(code):
    """
    Open-Meteo describes each day's weather with a number called a
    "WMO weather code". Numbers are hard to read, so we turn them into words.
    """
    if code in (0, 1):
        return "Sunny"       # clear or mainly clear sky
    if code in (2, 3):
        return "Cloudy"      # partly cloudy or overcast
    if code in (45, 48):
        return "Foggy"
    if code in (51, 53, 55, 56, 57):
        return "Drizzle"     # very light rain
    if code in (61, 63, 65, 66, 67, 80, 81, 82):
        return "Rainy"
    if code in (71, 73, 75, 77, 85, 86):
        return "Snowy"
    if code in (95, 96, 99):
        return "Stormy"
    return "Cloudy"          # anything unknown is treated as cloudy


def download_weather():
    # Build the web address (URL) that asks Open-Meteo for our data.
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={LATITUDE}&longitude={LONGITUDE}"
        f"&start_date={START_DATE}&end_date={END_DATE}"
        "&daily=temperature_2m_mean,relative_humidity_2m_mean,"
        "surface_pressure_mean,wind_speed_10m_mean,precipitation_sum,weather_code"
        f"&timezone={TIMEZONE.replace('/', '%2F')}"
        "&format=csv"
    )

    print(f"Downloading weather for {CITY_NAME} ...")
    urllib.request.urlretrieve(url, "data/_download.csv")

    # The first 3 lines of the file describe the location, so we skip them.
    df = pd.read_csv("data/_download.csv", skiprows=3)

    # Give the columns short, friendly names.
    df.columns = [
        "date", "temperature", "humidity", "pressure",
        "wind_speed", "rainfall", "weather_code",
    ]

    # Add a readable "condition" column (Sunny, Cloudy, ...).
    df["condition"] = df["weather_code"].apply(weather_code_to_condition)

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(df)} days of weather to {OUTPUT_FILE}")


if __name__ == "__main__":
    download_weather()
