# Weather Forecasting with Machine Learning: the beginner guide

This guide assumes you know nothing about Machine Learning. Read it from top
to bottom. Each stage explains the idea first, then tells you which file to
open and which command to run.

Every number in this guide is the real output of the code on the included
data. Nothing is made up. If you change the city or dates, your numbers will
be different.

---

## Part 1. An honest start: what this project can and cannot do

There are two very different things that people call "weather prediction".

| | This project | A real weather forecast |
|---|---|---|
| How it works | Looks for patterns in past days | Measures the air right now and simulates how it will move |
| What it uses | A table of old weather for one city | Satellites, radar, weather balloons, thousands of stations, supercomputers |
| Like... | Guessing tomorrow from a diary of old weather | A doctor running tests on you today |
| Can warn about an unusual storm? | No | Yes |

So this project is a **learning project**. It teaches you the full Machine
Learning workflow on real data. It must never be used for real decisions
(travel, farming, safety).

There are also two kinds of "prediction" inside ML, and beginners often mix
them up:

1. **Estimating from inputs given for the same day.** Example: "humidity is
   80% and pressure is 975, what is the temperature right now?" This is not
   forecasting, because nothing is about the future.
2. **Forecasting the future.** Example: "here is today's weather, what will
   tomorrow be?"

This project does number 2. You type today's weather, and the models
estimate tomorrow's.

---

## Part 2. The ideas, with everyday examples

**Machine Learning (ML).** Normally we give a computer rules. In ML we give it
examples and it finds the rules by itself.
*Example:* a child is not taught the rule for "dog". The child sees many dogs
and learns what a dog looks like.

**Supervised learning.** Learning from examples that include the correct
answer.
*Example:* flash cards. The front has a question, the back has the answer.
Our "front" is today's weather. Our "back" is what really happened tomorrow.

**Regression.** Guessing a **number**.
*Example:* guessing the price of a house. Here: tomorrow's temperature (31.2 °C).

**Classification.** Picking a **label** from a fixed list.
*Example:* sorting email into "spam" or "not spam". Here: "Rain" or "No rain",
and "Sunny / Cloudy / Drizzle / Rainy".

**Dataset.** A table of examples, like an Excel sheet. Each row is one day.

**Features.** The columns we give the model as clues (today's temperature,
humidity, pressure, wind speed, rainfall, and the season).

**Target variable.** The column we want the model to guess (for example,
tomorrow's temperature).
*Example:* in a house-price table, size and location are features, price is
the target.

**Data preprocessing.** Cleaning the data before use.
*Example:* washing and cutting vegetables before cooking.

**Missing values.** Empty cells. A sensor may have been switched off.
We fill a missing number using its neighbours: 30, ?, 34 becomes 30, 32, 34.

**Exploratory Data Analysis (EDA).** Looking at the data with summaries and
graphs before training.
*Example:* reading the whole exam paper before answering.

**Training set and testing set.** We split the days in two. The model studies
the training set. Then it takes an exam on the testing set, which it has
never seen.
*Example:* a teacher does not put the homework questions in the final exam.

**Data leakage.** When information from the exam sneaks into the studying.
The scores look great but they are fake. With weather, mixing dates randomly
causes this, because 14 June and 15 June are almost the same. So we split by
time: **older days for training, newest days for testing**.

**Feature selection.** Choosing which clues to use. Useless clues add noise.
We check with a correlation heatmap and with "feature importance".

**Model training.** The model adjusts itself until its guesses on the training
days are close to the real answers. In code this is `model.fit(...)`.

**Model evaluation.** Measuring how wrong the model is on the test days.

**Prediction.** Giving a trained model new inputs and reading its guess. In
code this is `model.predict(...)`.

**Baseline.** The simplest possible guess, used as a yardstick. Ours is
"tomorrow will be the same as today". A model is only useful if it beats the
baseline. Many tutorials skip this, and that hides the truth.

---

## Part 3. The project map

```text
weather_forecast/
├── data/weather.csv         real historical weather (included)
├── download_data.py         optional: get another city or newer dates
├── data_preprocessing.py    stage 1: clean
├── eda.py                   stage 2: explore
├── train_model.py           stage 3: train and test
├── prediction.py            stage 4: predict
├── app.py                   stage 5: dashboard
├── requirements.txt
├── README.md
└── GUIDE.md                 this file
```

How the data flows:

```text
data/weather.csv
      |
      v
data_preprocessing.py  --->  data/weather_clean.csv
      |
      +--> eda.py          --->  plots/*.png
      |
      v
train_model.py         --->  models/*.joblib, models/metrics.json
      |
      v
prediction.py          --->  used by app.py (the dashboard)
```

---

## Part 4. Set up your computer

### 4.1 Install Python

1. Go to https://www.python.org/downloads/ and download Python 3.10 or newer.
2. Run the installer. **On Windows, tick "Add Python to PATH"** on the first
   screen.
3. Open a terminal (Windows: search for "Command Prompt") and check:

```bash
python --version
```

It should print something like `Python 3.12.4`. On Mac or Linux, use
`python3` wherever this guide says `python`.

### 4.2 Open the project in VS Code

1. Install VS Code from https://code.visualstudio.com/.
2. Unzip the project folder.
3. In VS Code choose **File > Open Folder** and pick the `weather_forecast` folder.
4. Open the Extensions panel, search for "Python" (by Microsoft) and install it.
5. Open a terminal inside VS Code: **Terminal > New Terminal**.

### 4.3 Create a virtual environment and install the libraries

A virtual environment is a private box for this project's libraries, so they
do not clash with other projects.

```bash
python -m venv venv
```

Switch it on:

```bash
venv\Scripts\activate           # Windows
source venv/bin/activate        # Mac / Linux
```

You should now see `(venv)` at the start of the terminal line. Install the
libraries:

```bash
pip install -r requirements.txt
```

What each library is for:

| Library | Job |
|---|---|
| pandas | Work with tables of data |
| numpy | Fast maths |
| matplotlib, seaborn | Draw graphs |
| scikit-learn | The Machine Learning models |
| joblib | Save a trained model to a file |
| streamlit | Build the web dashboard |

---

## Part 5. The dataset

### 5.1 Where it comes from

The data comes from **Open-Meteo's Historical Weather API**
(https://open-meteo.com/en/docs/historical-weather-api). It is free for
non-commercial use, needs no account, and is licensed under CC BY 4.0, which
means you must give credit ("Weather data by Open-Meteo.com").

It is "reanalysis" data: scientists combined past measurements into a
complete, gap-free record. That is why it has no missing days.

A ready file is included: `data/weather.csv`, New Delhi, 1 January 2015 to
31 December 2025, 4,018 days.

### 5.2 Download another city (optional)

Open `download_data.py`, change `CITY_NAME`, `LATITUDE`, `LONGITUDE` and
`TIMEZONE` (search the web for "latitude longitude of your city"), then run:

```bash
python download_data.py
```

After changing the city, run stages 1 to 3 again. In `app.py` you may also
want to change the pressure slider limits to suit your city.

### 5.3 What each column means

| Column | Meaning | Unit | Example |
|---|---|---|---|
| date | The day | year-month-day | 2015-01-02 |
| temperature | Average air temperature that day | °C | 15.2 |
| humidity | How much water vapour is in the air | % | 83 |
| pressure | Weight of the air pressing down at ground level | hPa | 992.2 |
| wind_speed | Average wind speed | km/h | 7.0 |
| rainfall | Total rain that day | mm | 4.2 |
| weather_code | A standard code number for the day's weather | number | 55 |
| condition | The code turned into a word | text | Drizzle |

Sample of the file:

```text
date,temperature,humidity,pressure,wind_speed,rainfall,weather_code,condition
2015-01-01,16.3,68,991.2,6.6,0.0,3,Cloudy
2015-01-02,15.2,83,992.2,7.0,4.2,55,Drizzle
```

---

## Part 6. Stage 1: clean the data (`data_preprocessing.py`)

**The idea.** Raw data can have gaps and mistakes. A model that learns from
mistakes will make mistakes.

**What the file does.**

1. **Loads** the CSV with `pd.read_csv` and turns the date text into real dates.
2. **Sorts** by date and removes duplicate dates.
3. **Adds any skipped calendar days** as empty rows (`asfreq("D")`).
4. **Marks impossible values as missing.** Humidity must be 0 to 100, rainfall
   cannot be negative, and so on (see `VALID_RANGES`).
5. **Fills the gaps.** Numbers are filled by drawing a straight line between
   the neighbouring days (`interpolate`). A missing condition copies the
   previous day (`ffill`).
6. **Adds the season features.** The model needs to know the time of year.
   Day 365 and day 1 are neighbours, but the numbers look far apart. So we
   place the days on a circle and store the two coordinates of the point,
   `season_sin` and `season_cos`. Think of the hour hand of a clock: 12 and 1
   are next to each other on the dial.
7. **Adds the targets.** `shift(-1)` moves a column up one row, so each row
   also holds tomorrow's value. That is the answer the model must learn.
   A "rain day" means at least 1 mm of rain.

**Run it:**

```bash
python data_preprocessing.py
```

**Real output:**

```text
Loaded 4018 days, from 2015-01-01 to 2025-12-31
Missing or wrong values found and fixed: 0
Saved 4017 cleaned rows to data/weather_clean.csv
```

Zero problems were found because this source is already gap-free. The
cleaning code still matters: data from a real weather station often has gaps,
and then these same steps fix them. The last day is removed because it has no
"tomorrow" in the file, which is why 4,018 becomes 4,017.

---

## Part 7. Stage 2: explore the data (`eda.py`)

**The idea.** Look before you learn. Graphs show patterns and problems that a
table hides.

```bash
python eda.py
```

It prints a summary and saves six pictures in `plots/`.

**Real summary:**

```text
       temperature  humidity  pressure  wind_speed  rainfall
mean         24.70     62.19    983.63        9.21      2.08
min           6.80     10.00    967.10        2.00      0.00
max          39.30     96.00    998.20       24.30    122.70

Sunny 1287, Cloudy 1272, Drizzle 786, Rainy 672
```

**What the graphs show.**

- **Temperature over time:** a wave that repeats every year (summer, winter).
  This is why the season features help.
- **Monthly averages:** July and August are the wettest months (the monsoon).
- **Histograms:** rainfall is 0 on most days, with a few very large values.
- **Correlation heatmap:** temperature and pressure have a correlation of
  -0.86. When it is hot, pressure is low. Humidity and rainfall: +0.35.
- **Today vs tomorrow:** the dots form a tight diagonal line. Tomorrow's
  temperature is usually close to today's. Remember this. It explains the
  results later.

---

## Part 8. Stage 3: train and test the models (`train_model.py`)

### 8.1 Splitting by time

```text
|<------------- training: 3,213 days ------------->|<-- testing: 804 days -->|
2015-01-01                                2023-10-18 2023-10-19      2025-12-30
```

The model studies the older 80%. It is then tested on the newest 20%. We never
shuffle. This copies real life: you only ever have the past to predict the
future.

### 8.2 The algorithms and why each one is used

**Linear Regression** (for numbers). Draws the best straight line through the
data. *Example:* "for every extra hour of study, marks go up by 5." It is
simple and fast, and it suits us because tomorrow's value is close to a
straight-line mix of today's values.

**Decision Tree** (numbers or labels). A chain of yes/no questions, like the
game "20 Questions": "Is humidity above 70%? Yes. Did it rain today? Yes. Then
guess Rain." Easy to understand, but one tree can memorise the training days
too closely. That is called **overfitting**.

**Random Forest** (numbers or labels). Many trees, each trained on a slightly
different part of the data, and they vote. *Example:* asking 50 friends
instead of one. Usually steadier than a single tree.

**Logistic Regression** (labels only, despite its name). Gives a
**probability** between 0 and 1. *Example:* "72% chance of rain." We scale the
features first (`StandardScaler`) so that large numbers such as pressure (980)
do not drown out small ones.

We do not use every algorithm for every job:

| Job | Type | Models compared |
|---|---|---|
| Temperature, humidity, wind speed | Regression | Linear Regression, Decision Tree, Random Forest |
| Rain or no rain | Classification | Logistic Regression, Decision Tree, Random Forest Classifier |
| Condition | Classification | Logistic Regression, Decision Tree, Random Forest Classifier |

Linear Regression cannot pick labels, and Logistic Regression cannot guess
free numbers, so each is used only where it fits.

### 8.3 How we score the models

For numbers (regression). Suppose the real temperatures were 30 and 20, and
the model said 32 and 19. The mistakes are +2 and -1.

- **MAE (Mean Absolute Error):** average size of the mistake.
  (2 + 1) / 2 = 1.5. "On average I am off by 1.5 degrees."
- **MSE (Mean Squared Error):** average of the squared mistakes.
  (4 + 1) / 2 = 2.5. Squaring makes big mistakes count much more.
- **RMSE (Root Mean Squared Error):** square root of MSE. √2.5 ≈ 1.58. It is
  back in degrees, so it is easier to read than MSE.
- **R² score:** how much of the ups and downs the model explains. 1 is
  perfect. 0 means no better than always guessing the average.

For labels (classification).

- **Accuracy:** correct guesses divided by all guesses.
- **Confusion matrix:** a table that shows which mistakes were made. Rows are
  what really happened, columns are what the model guessed.

### 8.4 Run it

```bash
python train_model.py
```

### 8.5 The real results

```text
Training days: 3213  (2015-01-01 to 2023-10-18)
Testing days:  804  (2023-10-19 to 2025-12-30)

=== Predicting tomorrow's temperature ===
  Baseline: same as today    MAE=0.812   RMSE=1.092   R2=0.976
  Linear Regression          MAE=0.788   RMSE=1.053   R2=0.978
  Decision Tree              MAE=0.859   RMSE=1.138   R2=0.974
  Random Forest              MAE=0.809   RMSE=1.084   R2=0.977
  Best model: Linear Regression

=== Predicting tomorrow's humidity ===
  Baseline: same as today    MAE=3.899   RMSE=5.442   R2=0.929
  Linear Regression          MAE=3.926   RMSE=5.388   R2=0.931
  Decision Tree              MAE=4.204   RMSE=5.727   R2=0.922
  Random Forest              MAE=4.068   RMSE=5.469   R2=0.929
  Best model: Linear Regression

=== Predicting tomorrow's wind_speed ===
  Baseline: same as today    MAE=1.871   RMSE=2.581   R2=0.35
  Linear Regression          MAE=1.979   RMSE=2.493   R2=0.394
  Decision Tree              MAE=2.168   RMSE=2.732   R2=0.272
  Random Forest              MAE=2.144   RMSE=2.661   R2=0.309
  Best model: Linear Regression

=== Predicting tomorrow's rain ===
  Baseline: same as today      accuracy=0.853
  Baseline: always 'No rain'   accuracy=0.772
  Logistic Regression          accuracy=0.876
  Decision Tree                accuracy=0.864
  Random Forest Classifier     accuracy=0.868
  Best model: Logistic Regression

=== Predicting tomorrow's condition ===
  Baseline: same as today      accuracy=0.607
  Baseline: always 'Cloudy'    accuracy=0.32
  Logistic Regression          accuracy=0.582
  Decision Tree                accuracy=0.545
  Random Forest Classifier     accuracy=0.585
  Best model: Random Forest Classifier
```

### 8.6 What these results really mean

Read this part carefully. It is the most important lesson in the project.

1. **Temperature: R² = 0.978 looks amazing, but the baseline scores 0.976.**
   Saying "same as today" is almost as good. The model improves the average
   mistake from 0.81 °C to 0.79 °C. That is a real but tiny gain.
2. **Humidity:** the same story. The model has a slightly lower RMSE but a
   slightly higher MAE than the baseline. It is roughly a tie.
3. **Wind speed: R² is only 0.39.** Wind is hard to predict from these
   features. The model avoids big mistakes a little better (lower RMSE) but
   its average mistake is slightly worse than the baseline.
4. **Rain:** Logistic Regression is right on 87.6% of days, against 85.3% for
   "same as today". A small, real gain. Note that always saying "No rain"
   already gets 77.2%, because most days are dry. This is why accuracy alone
   can fool you. The confusion matrix for Logistic Regression is:

   ```text
                      guessed No rain   guessed Rain
   really No rain           579              42
   really Rain               58             125
   ```

   It caught 125 of the 183 rainy days and missed 58.
5. **Condition: the baseline wins.** The best model gets 58.5%, but "same as
   today" gets 60.7%. Our models did not beat the simple guess. This is an
   honest and common result.

**Why is the simple guess so hard to beat?** Weather changes slowly from one
day to the next, so "same as today" is right most of the time. The days when
it is wrong are days of sudden change (a storm arriving). To predict those you
need to know what is coming from far away, and a table of one city's past
weather does not contain that. This is exactly why real forecasting needs
satellites and physics.

**Which model is best, and why?** For the three number jobs Linear Regression
won. The link between today and tomorrow is close to a straight line, so the
simplest model fits it well, and the more flexible tree models partly learned
noise. For rain, Logistic Regression won for the same reason. For condition,
Random Forest was the best of the three models. The lesson: a more complex
model is not automatically better.

**One fair warning.** We chose the "best" model using the test scores. Strictly
speaking, that uses the exam to pick the winner. Professionals keep a third
slice of data, called a **validation set**, for choosing, and touch the test
set only once at the end. The differences here are so small that it does not
change the story, but you should know the proper way.

### 8.7 Feature importance

The Random Forest relied on today's temperature for about 99% of its
temperature guess. Every other feature scored under 1%. This is feature
selection telling you the truth: for tomorrow's temperature, today's
temperature is nearly the whole story.

---

## Part 9. Stage 4: make a prediction (`prediction.py`)

`predict_tomorrow(...)` takes today's weather, builds one row of features in
the same order used in training, and asks each saved model for its guess.
For rain it uses `predict_proba`, which returns a probability instead of just
a label.

```bash
python prediction.py
```

**Real output:**

```text
Today's weather: 15 July, 31.0 °C, 78% humidity, 975 hPa, 9 km/h wind, 6 mm rain
Estimate for tomorrow:
  Temperature:      31.1 °C
  Humidity:         77 %
  Wind speed:       9.2 km/h
  Chance of rain:   77 %
  Likely condition: Rainy
```

**How to read it.**

- "31.1 °C" really means "about 31 °C, usually within 1 °C" (the MAE is 0.79).
- "77% chance of rain" means: on past days that looked like this one, it
  rained the next day roughly three times out of four.
- "Rainy" is right only about 6 times in 10, so treat it as a hint.
- Values far outside what the model studied (for example 48 °C) give
  unreliable answers. A model cannot know about weather it never saw.

Change the numbers at the bottom of `prediction.py` and run it again to test
other days.

---

## Part 10. Stage 5: the dashboard (`app.py`)

```bash
streamlit run app.py
```

Your browser opens at http://localhost:8501. To stop the app, press
`Ctrl + C` in the terminal.

- **Sidebar:** sliders for today's date, temperature, humidity, pressure,
  wind speed and rainfall.
- **Prediction tab:** tomorrow's condition, temperature, humidity, wind speed
  and chance of rain.
- **Explore the data tab:** the graphs from stage 2.
- **Model performance tab:** the score table for each job, an
  actual-vs-predicted chart, and the confusion matrix.
- **How it works tab:** a short explanation and the limits.

**Test it:** set the date to 15 July, temperature 31, humidity 78, pressure
975, wind 9, rainfall 6. You should see the same answers as in Part 9. Then
set rainfall to 0 and humidity to 30 and watch the chance of rain fall.

---

## Part 11. How the whole thing works, in one page

1. `weather.csv` holds 11 years of daily weather.
2. `data_preprocessing.py` cleans it and puts tomorrow's values beside today's.
3. `train_model.py` shows the models 3,213 older days. For each day the model
   guesses tomorrow, compares with the truth, and adjusts itself to be less
   wrong. That adjusting is the "learning".
4. The models are then scored on 804 newer days that they never saw.
5. The best model for each job is saved to a file.
6. `app.py` loads those files. When you move a slider, your inputs go through
   the same feature steps and into the models, and the answers appear.

---

## Part 12. Limitations

- It knows one city. It is useless for any other place.
- It sees only five measurements at one point. It cannot see approaching
  weather systems.
- It predicts one day ahead only.
- It barely beats "same as today", and for condition it does not.
- It is weakest on sudden changes, which are the days people care about most.
- The data is a reanalysis, not raw station readings.
- The "condition" labels come from a code, and the line between "Cloudy" and
  "Drizzle" is fuzzy.
- Climate change means the future may not look like the past.

---

## Part 13. Future improvements

- Add yesterday's and the day before's values as extra features (lag features).
- Add a 7-day rolling average and "change since yesterday".
- Use hourly data instead of daily data.
- Add nearby cities, so the model can see weather on its way.
- Use a validation set and time-series cross-validation (`TimeSeriesSplit`).
- Tune the models with `GridSearchCV`.
- Try gradient boosting (XGBoost, LightGBM) or an LSTM neural network.
- Use better scores for rain: precision, recall and F1.
- Predict several days ahead.
- Show today's real forecast from a weather API next to the model's guess.

---

## Part 14. Viva and interview questions

**1. What is Machine Learning?**
Teaching a computer to find patterns from examples, instead of writing the
rules by hand.

**2. What is supervised learning?**
Learning from examples that include the correct answer. Our examples are
"today's weather" with the answer "tomorrow's weather".

**3. What is the difference between regression and classification?**
Regression predicts a number (temperature). Classification predicts a label
(Rain or No rain).

**4. What are features and targets in your project?**
Features: today's temperature, humidity, pressure, wind speed, rainfall, and
two season values. Targets: tomorrow's temperature, humidity, wind speed,
rain or no rain, and condition.

**5. Why did you not split the data randomly?**
Weather is a time series. Neighbouring days are very similar, so a random
split lets the model see days right next to its test days. That is data
leakage and gives falsely high scores. I split by time: the older 80% for
training and the newest 20% for testing.

**6. What is data leakage?**
When information that would not be available at prediction time gets into
training. It makes the scores look better than they really are.

**7. How did you handle missing values?**
Impossible values are marked as missing. Missing numbers are filled by linear
interpolation between neighbouring days, and a missing condition copies the
previous day. This dataset had none, but the code handles them.

**8. Why sin and cos for the date?**
The year is a circle. 31 December and 1 January are neighbours, but day
numbers 365 and 1 look far apart. Sin and cos place each day on a circle so
that the model sees them as close.

**9. Explain MAE, MSE, RMSE and R².**
MAE is the average size of the error. MSE is the average squared error, which
punishes large errors. RMSE is the square root of MSE, in the original unit.
R² is the share of the variation the model explains; 1 is perfect.

**10. What is a confusion matrix?**
A table of real labels against predicted labels. The diagonal shows correct
predictions and the other cells show which mistakes were made.

**11. Why is accuracy alone not enough?**
If 77% of days are dry, a model that always says "No rain" scores 77% while
being useless. You must compare with a baseline and look at the confusion
matrix.

**12. What is a baseline and what was yours?**
The simplest reasonable guess, used as a yardstick. Mine was "tomorrow will be
the same as today" (the persistence forecast), and for labels also "always
the most common label".

**13. Which model was best and why?**
Linear Regression for temperature, humidity and wind speed, Logistic
Regression for rain, and Random Forest for condition. The relationship between
today and tomorrow is close to linear, so simple models did well and the tree
models partly fitted noise.

**14. Did your models beat the baseline?**
Only slightly for temperature and rain, roughly a tie for humidity and wind,
and not for condition (58.5% against 60.7%). This shows that history from one
location is not enough for reliable forecasting.

**15. What is overfitting? How did you reduce it?**
When a model memorises the training data and does badly on new data. I
limited tree depth (`max_depth`), required a minimum number of days per leaf
(`min_samples_leaf`), and used Random Forest, which averages many trees.

**16. How does a Random Forest work?**
It trains many decision trees on random samples of the data and of the
features, then averages their answers (regression) or lets them vote
(classification).

**17. Why scale the features for Logistic Regression but not for trees?**
Logistic Regression combines the features in one formula, so a feature with
large numbers can dominate. Trees ask one yes/no question about one feature at
a time, so the scale does not matter.

**18. Your temperature R² is 0.978. Is your model excellent?**
No. The baseline gets 0.976. A high R² here mostly reflects that temperature
changes slowly, not that the model is clever.

**19. How is this different from a real weather forecast?**
Real forecasts use numerical weather prediction: current measurements from
satellites, radar and stations are fed into physics simulations on
supercomputers. My project only finds statistical patterns in one city's past.

**20. What does `random_state=42` do?**
It fixes the random choices, so the results are the same on every run. 42 has
no special meaning.

**21. What is joblib used for?**
Saving a trained model to a file so the dashboard can load it without
training again.

**22. What is Streamlit?**
A Python library that turns a Python script into a web page with sliders,
charts and tables, without writing HTML.

**23. How would you improve the project?**
Add lag features and rolling averages, use hourly data and nearby cities, use
a validation set with time-series cross-validation, tune the models, and try
gradient boosting.

**24. What is the difference between a validation set and a test set?**
The validation set is used to choose and tune models. The test set is used
once at the end for the final honest score.

---

## Data credit

Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changes made:
columns renamed and a `condition` column added.
