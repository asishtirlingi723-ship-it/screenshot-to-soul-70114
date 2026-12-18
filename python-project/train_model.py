"""
train_model.py
--------------
STAGE 3: Train the models, test them fairly, and save the best ones.

What this file does, in plain words:
  1. Loads the cleaned data.
  2. Splits it by TIME: the older 80% is for learning ("training"),
     the newest 20% is for the exam ("testing").
  3. Trains several models for each prediction job.
  4. Scores every model on the exam days it has never seen.
  5. Saves the best model for each job in the models/ folder,
     plus a report (models/metrics.json).

Run it with:   python train_model.py     (run data_preprocessing.py first)
"""

import json
import os

import joblib   # joblib: saves a trained model to a file
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from data_preprocessing import (
    CLASSIFICATION_TARGETS, CLEAN_FILE, FEATURES, RAIN_DAY_MM, REGRESSION_TARGETS,
)

MODEL_FOLDER = "models"
TEST_FRACTION = 0.2    # the newest 20% of days are kept for testing
RANDOM_STATE = 42      # a fixed "seed" so you get the same result every run


# ---------------------------------------------------------------------------
# Step 1: split the data by time
# ---------------------------------------------------------------------------
def split_by_time(df):
    """
    Older days -> training set.  Newest days -> testing set.

    We do NOT shuffle the rows. If we mixed the dates, the model could study
    15 June and then be "tested" on 14 June, which is almost the same weather.
    That is cheating, and it is called DATA LEAKAGE.
    """
    split_index = int(len(df) * (1 - TEST_FRACTION))
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]
    return train, test


# ---------------------------------------------------------------------------
# Step 2: the models we want to compare
# ---------------------------------------------------------------------------
def regression_models():
    """Models that guess a NUMBER (temperature, humidity, wind speed)."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=50, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
    }


def classification_models():
    """Models that pick a LABEL (Rain / No rain, or Sunny / Cloudy / ...)."""
    return {
        # Logistic Regression works best when all features are on a similar
        # scale, so StandardScaler rescales them first.
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=RANDOM_STATE),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=50, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
    }


# ---------------------------------------------------------------------------
# Step 3: scoring
# ---------------------------------------------------------------------------
def regression_scores(name, actual, predicted):
    """Four ways to measure how wrong the number guesses are."""
    mse = mean_squared_error(actual, predicted)
    return {
        "model": name,
        "mae": round(float(mean_absolute_error(actual, predicted)), 3),  # average size of the mistake
        "mse": round(float(mse), 3),                                     # average squared mistake
        "rmse": round(float(np.sqrt(mse)), 3),                           # square root of MSE
        "r2": round(float(r2_score(actual, predicted)), 3),              # 1.0 = perfect, 0 = useless
    }


def classification_scores(name, actual, predicted, labels):
    """Accuracy and the confusion matrix for label guesses."""
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(actual, predicted)), 3),  # share of correct guesses
        # Rows = what really happened, columns = what the model guessed.
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
    }


# ---------------------------------------------------------------------------
# Step 4: train + test for the number jobs
# ---------------------------------------------------------------------------
def train_regression(train, test, report, test_predictions):
    for name, target in REGRESSION_TARGETS.items():
        print(f"\n=== Predicting tomorrow's {name} ===")
        X_train, y_train = train[FEATURES], train[target]
        X_test, y_test = test[FEATURES], test[target]

        # A "baseline" is the simplest possible guess. Here: "tomorrow will be
        # the same as today". A model is only useful if it beats this.
        results = [regression_scores("Baseline: same as today", y_test, X_test[name])]

        best_model, best_name, best_rmse = None, None, None
        for model_name, model in regression_models().items():
            model.fit(X_train, y_train)             # the model LEARNS here
            predicted = model.predict(X_test)       # the model takes the EXAM here
            scores = regression_scores(model_name, y_test, predicted)
            results.append(scores)
            if best_rmse is None or scores["rmse"] < best_rmse:
                best_model, best_name, best_rmse = model, model_name, scores["rmse"]

        for row in results:
            print(f"  {row['model']:<26} MAE={row['mae']:<7} RMSE={row['rmse']:<7} R2={row['r2']}")
        print(f"  Best model: {best_name}")

        joblib.dump(best_model, os.path.join(MODEL_FOLDER, f"{name}_model.joblib"))
        report["regression"][name] = {"results": results, "best": best_name}
        test_predictions[f"{name}_actual"] = y_test.values
        test_predictions[f"{name}_predicted"] = np.round(best_model.predict(X_test), 2)


# ---------------------------------------------------------------------------
# Step 5: train + test for the label jobs
# ---------------------------------------------------------------------------
def train_classification(train, test, report, test_predictions):
    for name, target in CLASSIFICATION_TARGETS.items():
        print(f"\n=== Predicting tomorrow's {name} ===")
        X_train, y_train = train[FEATURES], train[target]
        X_test, y_test = test[FEATURES], test[target]
        labels = sorted(y_train.unique())

        # Baseline 1: "tomorrow will be the same as today".
        if name == "rain":
            same_as_today = np.where(test["rainfall"] >= RAIN_DAY_MM, "Rain", "No rain")
        else:
            same_as_today = test["condition"]
        # Baseline 2: always give the most common answer from the training days.
        most_common = y_train.mode()[0]
        always_common = [most_common] * len(y_test)

        results = [
            classification_scores("Baseline: same as today", y_test, same_as_today, labels),
            classification_scores(f"Baseline: always '{most_common}'", y_test, always_common, labels),
        ]

        best_model, best_name, best_accuracy = None, None, None
        for model_name, model in classification_models().items():
            model.fit(X_train, y_train)
            predicted = model.predict(X_test)
            scores = classification_scores(model_name, y_test, predicted, labels)
            results.append(scores)
            if best_accuracy is None or scores["accuracy"] > best_accuracy:
                best_model, best_name, best_accuracy = model, model_name, scores["accuracy"]

        for row in results:
            print(f"  {row['model']:<28} accuracy={row['accuracy']}")
        print(f"  Best model: {best_name}")

        joblib.dump(best_model, os.path.join(MODEL_FOLDER, f"{name}_model.joblib"))
        report["classification"][name] = {"labels": labels, "results": results, "best": best_name}
        test_predictions[f"{name}_actual"] = y_test.values
        test_predictions[f"{name}_predicted"] = best_model.predict(X_test)


# ---------------------------------------------------------------------------
# Step 6: which features matter most?
# ---------------------------------------------------------------------------
def feature_importance(train):
    """
    A Random Forest can tell us how much it relied on each feature.
    The numbers add up to 1. A bigger number means a more useful clue.
    """
    forest = RandomForestRegressor(n_estimators=50, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE)
    forest.fit(train[FEATURES], train["temperature_tomorrow"])
    return {feature: round(float(score), 3) for feature, score in zip(FEATURES, forest.feature_importances_)}


def train_all():
    os.makedirs(MODEL_FOLDER, exist_ok=True)
    df = pd.read_csv(CLEAN_FILE, parse_dates=["date"])
    train, test = split_by_time(df)

    print(f"Training days: {len(train)}  ({train['date'].min().date()} to {train['date'].max().date()})")
    print(f"Testing days:  {len(test)}  ({test['date'].min().date()} to {test['date'].max().date()})")

    report = {
        "features": FEATURES,
        "split": {
            "train_rows": len(train), "test_rows": len(test),
            "train_start": str(train["date"].min().date()), "train_end": str(train["date"].max().date()),
            "test_start": str(test["date"].min().date()), "test_end": str(test["date"].max().date()),
        },
        "regression": {},
        "classification": {},
    }
    test_predictions = pd.DataFrame({"date": test["date"].dt.date.values})

    train_regression(train, test, report, test_predictions)
    train_classification(train, test, report, test_predictions)
    report["feature_importance_for_temperature"] = feature_importance(train)

    with open(os.path.join(MODEL_FOLDER, "metrics.json"), "w") as file:
        json.dump(report, file, indent=2)
    test_predictions.to_csv(os.path.join(MODEL_FOLDER, "test_predictions.csv"), index=False)

    print(f"\nSaved the best models and the report in the {MODEL_FOLDER}/ folder.")


if __name__ == "__main__":
    train_all()
