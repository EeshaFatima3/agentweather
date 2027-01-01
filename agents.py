from typing import TypedDict
from alerts import make_alert_agent, save
from report import make_report_agent
import joblib
import numpy as np
import pandas as pd
import torch
from langgraph.graph import END, START, StateGraph
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn
from drift import make_drift_agent

from features import TARGETS
from upload import get_project

project = get_project()
fs = project.get_feature_store()
registry = project.get_model_registry()


class State(TypedDict, total=False):
    forecasts: list
    alerts: list
    hazards: list
    report: str
    drift: list


class Forecaster(nn.Module):
    def __init__(self, n_inputs):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, 64, batch_first=True)
        self.out = nn.Linear(64, len(TARGETS))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(h[:, -1])


def predict(target, data):
    """Predictions for the 24 hours after the latest row."""
    models = registry.get_models(f"weather_{target}")
    best = min(models, key=lambda m: m.training_metrics["rmse"])
    folder = best.download()

    if best.description == "random_forest":
        model = joblib.load(f"{folder}/rf_{target}.joblib")
        return model.predict(data[model.feature_names_in_].tail(24))

    if best.description == "sarimax":
        params = joblib.load(f"{folder}/sarimax_{target}.joblib")
        series = data[target].to_numpy(float)[-2160:]
        model = SARIMAX(series, order=(2, 0, 1),
                        seasonal_order=(0, 1, 1, 24))
        return model.smooth(params).forecast(24)

    info = joblib.load(f"{folder}/lstm_info.joblib")
    X = data[info["inputs"]].to_numpy("float32")
    X = (X - info["x_mean"]) / info["x_std"]
    windows = np.stack([X[i - 47:i + 1]
                        for i in range(len(X) - 24, len(X))])
    model = Forecaster(len(info["inputs"]))
    model.load_state_dict(torch.load(f"{folder}/lstm.pt"))
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(windows)).numpy()
    i = TARGETS.index(target)
    return out[:, i] * info["y_std"][i] + info["y_mean"][i]


def forecast_agent(state: State):
    data = fs.get_feature_group("weather_features", version=3).read()
    data = data.sort_values("event_id").reset_index(drop=True)
    latest = int(data["event_id"].iloc[-1])

    p = {t: predict(t, data) for t in TARGETS}
    values = {
        "temperature": p["temperature"],
        "humidity": np.clip(p["humidity"], 0, 100),
        "precip_mm": np.clip(p["precip_mm"], 0, None),
        "rain_probability": np.clip(p["rain"], 0, 1) * 100,
        "wind_speed": np.clip(p["wind_speed"], 0, None),
        "wind_deg": np.degrees(np.arctan2(p["wind_sin"],
                                          p["wind_cos"])) % 360,
        "uv_index": np.clip(p["uv_index"], 0, None),
        "aqi": np.clip(p["aqi"], 0, 500),
    }
    rows = [{"made_at": latest,
             "forecast_time": latest + 3600 * (h + 1),
             "metric": metric,
             "value": float(series[h])}
            for metric, series in values.items() for h in range(24)]

    save(fs, "forecast_ledger", ["made_at", "forecast_time", "metric"], rows)
    return {"forecasts": rows}

graph = StateGraph(State)
graph.add_node("forecast", forecast_agent)
graph.add_node("alert", make_alert_agent(fs))
graph.add_node("weather_report", make_report_agent(fs))
graph.add_node("drift_check", make_drift_agent(fs, registry))
graph.add_edge(START, "forecast")
graph.add_edge("forecast", "alert")
graph.add_edge("alert", "weather_report")
graph.add_edge("weather_report", "drift_check")
graph.add_edge("drift_check", END)
app = graph.compile()

if __name__ == "__main__":
    result = app.invoke({})
    for row in result["alerts"]:
        print(f"\n{row['audience']}: {row['message']}")
    print("\n" + result["report"])
    print("\nDrift events:", len(result["drift"]))
    for row in result["drift"]:
        print(row["metric"], row["drift_type"], round(row["score"], 2), row["action"])