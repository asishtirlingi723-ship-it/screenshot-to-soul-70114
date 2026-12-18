"""
app.py
------
STAGE 5: The Streamlit dashboard.

Run it with:   streamlit run app.py
(Run data_preprocessing.py and train_model.py first.)
"""

import datetime
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from prediction import load_models, predict_tomorrow

CLEAN_FILE = "data/weather_clean.csv"
METRICS_FILE = "models/metrics.json"
PREDICTIONS_FILE = "models/test_predictions.csv"

CONDITION_ICONS = {
    "Sunny": "☀️", "Cloudy": "☁️", "Drizzle": "🌦️", "Rainy": "🌧️",
    "Foggy": "🌫️", "Snowy": "❄️", "Stormy": "⛈️",
}

st.set_page_config(page_title="Weather Forecasting with ML", page_icon="🌦️", layout="wide")


# st.cache_... makes Streamlit load these only once, so the app stays fast.
@st.cache_resource
def get_models():
    return load_models()


@st.cache_data
def get_data():
    return pd.read_csv(CLEAN_FILE, parse_dates=["date"])


@st.cache_data
def get_metrics():
    with open(METRICS_FILE) as file:
        return json.load(file)


# ---------------------------------------------------------------------------
# Check that the earlier stages were run
# ---------------------------------------------------------------------------
if not (os.path.exists(CLEAN_FILE) and os.path.exists(METRICS_FILE)):
    st.error(
        "The cleaned data or the trained models are missing. In your terminal run "
        "`python data_preprocessing.py` and then `python train_model.py`, then reload this page."
    )
    st.stop()

models = get_models()
data = get_data()
metrics = get_metrics()

# ---------------------------------------------------------------------------
# Title and introduction
# ---------------------------------------------------------------------------
st.title("🌦️ Weather Forecasting with Machine Learning")
st.write(
    "Enter **today's** weather on the left. Five models that studied "
    f"{metrics['split']['train_rows']:,} past days will estimate **tomorrow's** weather."
)
st.info(
    "This is a learning project. It guesses from past patterns only. Real forecasts use "
    "satellites, radar and physics simulations, so do not use this for real decisions."
)

# ---------------------------------------------------------------------------
# Sidebar: the input fields
# ---------------------------------------------------------------------------
latest = data.iloc[-1]   # the most recent day in the data, used as a starting point

st.sidebar.header("Today's weather")
date = st.sidebar.date_input("Date", value=datetime.date.today())
temperature = st.sidebar.slider("Temperature (°C)", -10.0, 50.0, float(latest["temperature"]), 0.5)
humidity = st.sidebar.slider("Humidity (%)", 0, 100, int(latest["humidity"]))
pressure = st.sidebar.slider("Pressure (hPa)", 950.0, 1010.0, float(latest["pressure"]), 0.5)
wind_speed = st.sidebar.slider("Wind speed (km/h)", 0.0, 40.0, float(latest["wind_speed"]), 0.5)
rainfall = st.sidebar.slider("Rainfall today (mm)", 0.0, 100.0, float(latest["rainfall"]), 0.5)

result = predict_tomorrow(models, date, temperature, humidity, pressure, wind_speed, rainfall)

tab_predict, tab_explore, tab_models, tab_about = st.tabs(
    ["Prediction", "Explore the data", "Model performance", "How it works"]
)

# ---------------------------------------------------------------------------
# Tab 1: the prediction
# ---------------------------------------------------------------------------
with tab_predict:
    st.subheader("Estimate for tomorrow")
    icon = CONDITION_ICONS.get(result["condition"], "🌡️")
    st.markdown(f"## {icon} {result['condition']}")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Temperature", f"{result['temperature']} °C", f"{result['temperature'] - temperature:+.1f} °C vs today")
    col2.metric("Humidity", f"{result['humidity']:.0f} %")
    col3.metric("Wind speed", f"{result['wind_speed']} km/h")
    col4.metric("Chance of rain", f"{result['rain_probability']:.0f} %")
    st.progress(int(result["rain_probability"]), text="Chance of at least 1 mm of rain")

    temperature_scores = next(
        row for row in metrics["regression"]["temperature"]["results"]
        if row["model"] == metrics["regression"]["temperature"]["best"]
    )
    st.caption(
        f"How far to trust this: on {metrics['split']['test_rows']} test days the temperature model "
        f"was wrong by {temperature_scores['mae']} °C on average."
    )

# ---------------------------------------------------------------------------
# Tab 2: graphs of the historical data
# ---------------------------------------------------------------------------
with tab_explore:
    st.subheader("What the historical data looks like")
    st.write(f"{len(data):,} days, from {data['date'].min().date()} to {data['date'].max().date()}.")

    st.markdown("**Daily temperature (°C)**")
    st.line_chart(data.set_index("date")["temperature"])

    monthly = data.assign(month=data["date"].dt.month).groupby("month")[["temperature", "humidity", "rainfall"]].mean()
    left, right = st.columns(2)
    left.markdown("**Average temperature per month (°C)**")
    left.bar_chart(monthly["temperature"])
    right.markdown("**Average daily rainfall per month (mm)**")
    right.bar_chart(monthly["rainfall"])

    left, right = st.columns(2)
    left.markdown("**Days of each condition**")
    left.bar_chart(data["condition"].value_counts())
    right.markdown("**How the measurements move together**")
    figure, axis = plt.subplots(figsize=(5, 3.6))
    numbers = data[["temperature", "humidity", "pressure", "wind_speed", "rainfall"]]
    sns.heatmap(numbers.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axis)
    right.pyplot(figure)
    plt.close(figure)

# ---------------------------------------------------------------------------
# Tab 3: how good are the models?
# ---------------------------------------------------------------------------
with tab_models:
    split = metrics["split"]
    st.subheader("Model performance on days the models never saw")
    st.write(
        f"Trained on {split['train_rows']:,} days ({split['train_start']} to {split['train_end']}), "
        f"tested on {split['test_rows']:,} later days ({split['test_start']} to {split['test_end']})."
    )

    job = st.selectbox("Choose a prediction job", ["temperature", "humidity", "wind_speed", "rain", "condition"])

    if job in metrics["regression"]:
        info = metrics["regression"][job]
        table = pd.DataFrame(info["results"]).rename(
            columns={"model": "Model", "mae": "MAE", "mse": "MSE", "rmse": "RMSE", "r2": "R²"}
        )
        st.dataframe(table, hide_index=True)
        st.success(f"Best model: {info['best']} (lowest RMSE). Lower MAE, MSE and RMSE are better. R² closer to 1 is better.")
        st.caption("Compare with the Baseline row. A model is only useful if it beats that simple guess.")

        if os.path.exists(PREDICTIONS_FILE):
            predictions = pd.read_csv(PREDICTIONS_FILE, parse_dates=["date"]).set_index("date")
            st.markdown("**Actual vs predicted on the test days**")
            st.line_chart(predictions[[f"{job}_actual", f"{job}_predicted"]])
    else:
        info = metrics["classification"][job]
        table = pd.DataFrame([{"Model": row["model"], "Accuracy": row["accuracy"]} for row in info["results"]])
        st.dataframe(table, hide_index=True)
        st.success(f"Best model: {info['best']} (highest accuracy).")
        st.caption("Compare with the Baseline rows. A model is only useful if it beats those simple guesses.")

        best = next(row for row in info["results"] if row["model"] == info["best"])
        st.markdown(f"**Confusion matrix for {info['best']}**")
        figure, axis = plt.subplots(figsize=(5, 3.6))
        sns.heatmap(
            best["confusion_matrix"], annot=True, fmt="d", cmap="Blues",
            xticklabels=info["labels"], yticklabels=info["labels"], ax=axis,
        )
        axis.set_xlabel("What the model guessed")
        axis.set_ylabel("What really happened")
        st.pyplot(figure)
        plt.close(figure)
        st.caption("Numbers on the diagonal are correct guesses. Everything else is a mistake.")

# ---------------------------------------------------------------------------
# Tab 4: explanation
# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("How this project works")
    st.markdown(
        """
1. **Data**: several years of real daily weather for one city.
2. **Cleaning**: missing or impossible values are fixed.
3. **Learning**: each model studies the older days. For every day it sees today's
   weather and what really happened the next day.
4. **Testing**: the models are scored on the newest days, which they never studied.
5. **Predicting**: you enter today's weather and the best models estimate tomorrow.

**Limits you should know**

- The models know only one city and only five measurements.
- They cannot see clouds, storms or winds that are on their way.
- They predict only one day ahead.
- Real weather services use physics simulations fed by satellites, radar and
  weather balloons. This project cannot replace them.
        """
    )
    st.caption("Weather data by Open-Meteo.com (CC BY 4.0).")
