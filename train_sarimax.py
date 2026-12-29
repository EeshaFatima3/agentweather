import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

from features import TARGETS, add_targets

data = pd.read_csv("features.csv", parse_dates=["timestamp"])
data = add_targets(data).dropna().reset_index(drop=True)
split = int(len(data) * 0.8)  # same split as train.py
start = split - 720

results = []
for target in TARGETS:
    print("Training", target)
    series = data[target].to_numpy(dtype=float)

    # Fit on the 90 days before the test period (keeps it fast)
    fit = SARIMAX(series[split - 24 - 2160:split - 24], order=(2, 0, 1),
                  seasonal_order=(0, 1, 1, 24)).fit(disp=False)
    joblib.dump(fit.params, f"models/sarimax_{target}.joblib")
    res = fit.apply(series[start:])

    # Forecast exactly 24 hours ahead from every test hour
    T = res.model.ssm["transition"]
    Z = res.model.ssm["design"]
    weights = Z @ np.linalg.matrix_power(T, 23)
    states = res.predicted_state[:, split - start + 1:]
    predicted = (weights @ states).ravel()

    if target not in ["temperature", "wind_sin", "wind_cos"]:
        predicted = predicted.clip(min=0)

    actual = data[f"target_{target}"].iloc[split:]
    results.append({
        "target": target,
        "model": "sarimax",
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "MAE": mean_absolute_error(actual, predicted),
        "R2": r2_score(actual, predicted),
    })

new = pd.DataFrame(results).round(3)
old = pd.read_csv("metrics.csv")
old = old[old["model"] != "sarimax"]
pd.concat([old, new]).to_csv("metrics.csv", index=False)
print(new.to_string(index=False))