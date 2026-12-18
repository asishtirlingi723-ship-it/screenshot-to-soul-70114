"""
Turns the Python project's trained models and data into JSON for the web dashboard.

Usage (from a folder where the Python project has been run, so models/ exists):
    python /dev-server/scripts/export_web_models.py /dev-server
Writes public/models.json, src/data/summary.json and src/test/fixtures/predictions.json.
"""
import json, os, sys
sys.path.insert(0, os.getcwd())
import joblib, numpy as np, pandas as pd
from data_preprocessing import FEATURES
from prediction import load_models, predict_tomorrow

out = sys.argv[1]
models = load_models()

def r(x, n=5):
    return [round(float(v), n) for v in x]

def export(model):
    name = type(model).__name__
    if name == "LinearRegression":
        return {"kind": "linear", "coef": r(model.coef_, 6), "intercept": round(float(model.intercept_), 6)}
    if name == "Pipeline":
        sc, lr = model.steps[0][1], model.steps[1][1]
        return {"kind": "logistic", "classes": list(lr.classes_), "mean": r(sc.mean_, 6), "scale": r(sc.scale_, 6),
                "coef": [r(c, 6) for c in lr.coef_], "intercept": r(lr.intercept_, 6)}
    trees = model.estimators_ if hasattr(model, "estimators_") else [model]
    is_clf = hasattr(model, "classes_")
    res = {"kind": "forest", "trees": []}
    if is_clf:
        res["classes"] = list(model.classes_)
    for est in trees:
        t = est.tree_
        vals = []
        for i in range(t.node_count):
            if t.children_left[i] == -1:
                v = t.value[i][0]
                vals.append(r(v / v.sum(), 3) if is_clf else round(float(v[0]), 3))
            else:
                vals.append(0)
        res["trees"].append({
            "f": [int(x) for x in t.feature], "t": r(t.threshold, 3),
            "l": [int(x) for x in t.children_left], "r": [int(x) for x in t.children_right], "v": vals,
        })
    return res

json.dump({k: export(m) for k, m in models.items()}, open(f"{out}/public/models.json", "w"), separators=(",", ":"))

df = pd.read_csv("data/weather_clean.csv", parse_dates=["date"])
metrics = json.load(open("models/metrics.json"))
preds = pd.read_csv("models/test_predictions.csv")
nums = ["temperature", "humidity", "pressure", "wind_speed", "rainfall"]
df["month"] = df.date.dt.month
monthly = df.groupby("month").agg(temperature=("temperature", "mean"), humidity=("humidity", "mean"),
    rainfall=("rainfall", "mean"), rainDays=("rainfall", lambda s: (s >= 1).mean() * 100)).round(1)
ym = df.set_index("date")["temperature"].resample("MS").mean().round(1)
latest = df.iloc[-1]
summary = {
    "city": "New Delhi",
    "rows": len(df), "start": str(df.date.min().date()), "end": str(df.date.max().date()),
    "metrics": metrics,
    "monthly": [{"month": int(m), **row} for m, row in monthly.to_dict("index").items()],
    "monthlySeries": [{"date": d.strftime("%Y-%m"), "temperature": float(v)} for d, v in ym.items()],
    "conditionCounts": df.condition.value_counts().to_dict(),
    "correlation": {"labels": nums, "values": df[nums].corr().round(2).values.tolist()},
    "testSeries": [{"date": row.date, "actual": row.temperature_actual, "predicted": row.temperature_predicted} for row in preds.itertuples()],
    "sampleRows": json.loads(df.head(5)[["date"] + nums + ["condition"]].assign(date=lambda d: d.date.dt.strftime("%Y-%m-%d")).to_json(orient="records")),
    "latest": {"date": str(latest.date.date()), **{k: float(latest[k]) for k in nums}},
    "ranges": {k: [float(df[k].min()), float(df[k].max())] for k in nums},
}
json.dump(summary, open(f"{out}/src/data/summary.json", "w"), separators=(",", ":"))

cases = [("2025-07-15", 31.0, 78, 975.0, 9.0, 6.0), ("2025-01-05", 12.5, 85, 992.0, 5.5, 0.0),
         ("2024-05-20", 36.0, 22, 976.5, 14.0, 0.0), ("2024-09-02", 28.4, 88, 978.0, 7.2, 24.5),
         ("2023-11-11", 21.0, 55, 988.0, 4.0, 0.2), ("2024-02-29", 18.2, 64, 986.4, 11.3, 1.5)]
fixture = []
for c in cases:
    res = predict_tomorrow(models, *c)
    fixture.append({"input": dict(zip(["date", "temperature", "humidity", "pressure", "windSpeed", "rainfall"], c)), "expected": res})
json.dump(fixture, open(f"{out}/src/test/fixtures/predictions.json", "w"), indent=1)
print("exported")
