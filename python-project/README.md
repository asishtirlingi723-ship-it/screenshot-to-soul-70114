# Weather Forecasting with Machine Learning

A beginner-friendly project that learns from 11 years of real daily weather
(New Delhi, 2015-2025) and estimates **tomorrow's** temperature, humidity,
wind speed, chance of rain and weather condition from **today's** weather.

> This is a learning project. It guesses from past patterns only and is not a
> real weather forecast.

## Quick start

```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac / Linux

pip install -r requirements.txt

python data_preprocessing.py     # 1. clean the data
python eda.py                    # 2. draw graphs into plots/
python train_model.py            # 3. train and test the models
python prediction.py             # 4. try one prediction
streamlit run app.py             # 5. open the dashboard
```

Read **GUIDE.md** for the full step-by-step explanation.

## Folder structure

```text
weather_forecast/
├── data/
│   └── weather.csv          real historical weather (included)
├── download_data.py         optional: download another city or newer dates
├── data_preprocessing.py    stage 1: clean the data
├── eda.py                   stage 2: explore the data with graphs
├── train_model.py           stage 3: train, test and save the models
├── prediction.py            stage 4: predict with the saved models
├── app.py                   stage 5: Streamlit dashboard
├── requirements.txt         libraries to install
├── GUIDE.md                 the full beginner guide
└── README.md
```

These are created when you run the files: `data/weather_clean.csv`, `plots/`, `models/`.

## Data credit

Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Free for
non-commercial use. Changes made: columns renamed and a `condition` column added.
