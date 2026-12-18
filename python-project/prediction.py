"""
prediction.py
-------------
STAGE 4: Use the saved models to predict tomorrow's weather.

You give it TODAY's weather. It returns its estimate for TOMORROW.

Run it with:   python prediction.py     (run train_model.py first)
"""

import os

import joblib
import pandas as pd

from data_preprocessing import FEATURES, season_features

MODEL_FOLDER = "models"
MODEL_NAMES = ["temperature", "humidity", "wind_speed", "rain", "condition"]


def load_models():
    """Load the five saved models from the models/ folder."""
    models = {}
    for name in MODEL_NAMES:
        path = os.path.join(MODEL_FOLDER, f"{name}_model.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing. Run 'python train_model.py' first.")
        models[name] = joblib.load(path)
    return models


def build_features(date, temperature, humidity, pressure, wind_speed, rainfall):
    """Put today's weather into a one-row table, in the order the models expect."""
    day_of_year = pd.Timestamp(date).dayofyear
    season_sin, season_cos = season_features(day_of_year)
    row = {
        "temperature": temperature,
        "humidity": humidity,
        "pressure": pressure,
        "wind_speed": wind_speed,
        "rainfall": rainfall,
        "season_sin": season_sin,
        "season_cos": season_cos,
    }
    return pd.DataFrame([row])[FEATURES]


def predict_tomorrow(models, date, temperature, humidity, pressure, wind_speed, rainfall):
    """Return the models' estimates for the day after `date`."""
    features = build_features(date, temperature, humidity, pressure, wind_speed, rainfall)

    # predict_proba gives the chance of each label. We pick the "Rain" chance.
    rain_model = models["rain"]
    rain_chances = rain_model.predict_proba(features)[0]
    rain_chance = rain_chances[list(rain_model.classes_).index("Rain")]

    # Humidity and wind are clipped so we never show an impossible number.
    humidity_guess = float(models["humidity"].predict(features)[0])
    wind_guess = float(models["wind_speed"].predict(features)[0])

    return {
        "temperature": round(float(models["temperature"].predict(features)[0]), 1),
        "humidity": round(min(max(humidity_guess, 0), 100), 0),
        "wind_speed": round(max(wind_guess, 0), 1),
        "rain_probability": round(float(rain_chance) * 100, 0),
        "condition": str(models["condition"].predict(features)[0]),
    }


if __name__ == "__main__":
    # An example: a hot, humid monsoon day in New Delhi.
    models = load_models()
    result = predict_tomorrow(
        models,
        date="2025-07-15",
        temperature=31.0,   # °C
        humidity=78,        # %
        pressure=975.0,     # hPa
        wind_speed=9.0,     # km/h
        rainfall=6.0,       # mm
    )
    print("Today's weather: 15 July, 31.0 °C, 78% humidity, 975 hPa, 9 km/h wind, 6 mm rain")
    print("Estimate for tomorrow:")
    print(f"  Temperature:      {result['temperature']} °C")
    print(f"  Humidity:         {result['humidity']:.0f} %")
    print(f"  Wind speed:       {result['wind_speed']} km/h")
    print(f"  Chance of rain:   {result['rain_probability']:.0f} %")
    print(f"  Likely condition: {result['condition']}")
