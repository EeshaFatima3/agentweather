import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import TARGETS, add_targets

data = pd.read_csv("features.csv", parse_dates=["timestamp"])
data = add_targets(data).dropna()

inputs = [c for c in data.columns
          if c != "timestamp" and not c.startswith("target_")]

# Oldest 80% to train, newest 20% to test, with a 24-hour gap
split = int(len(data) * 0.8)
train, valid = data.iloc[:split - 24], data.iloc[split:]

os.makedirs("models", exist_ok=True)
results = []


def score(target, model_name, actual, predicted):
    results.append({
        "target": target,
        "model": model_name,
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE": mean_absolute_error(actual, predicted),
        "R2": r2_score(actual, predicted),
    })


for target in TARGETS:
    print("Training", target)
    actual = valid[f"target_{target}"]
    # Baseline: the value 24 hours before the time being predicted
    score(target, "baseline", actual, valid[target])

    model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                  n_jobs=-1, random_state=42)
    model.fit(train[inputs], train[f"target_{target}"])
    score(target, "random_forest", actual, model.predict(valid[inputs]))
    joblib.dump(model, f"models/rf_{target}.joblib", compress=3)

table = pd.DataFrame(results).round(3)
table.to_csv("metrics.csv", index=False)
print(table.to_string(index=False))