import os
import time

import numpy as np
import pandas as pd
import requests

from alerts import save

DATA_LIMIT = 1.0   # shift in mean, measured in standard deviations
MODEL_LIMIT = 1.5  # recent RMSE divided by testing RMSE


def data_drift(data):
    times = pd.to_datetime(data["event_id"], unit="s", utc=True)
    now = times.max()
    gap = (times.dt.dayofyear - now.dayofyear).abs()
    season = np.minimum(gap, 365 - gap) <= 15
    old = data[season & (times < now - pd.Timedelta("30D"))]
    live = data[times > now - pd.Timedelta("7D")]

    events = []
    for m in ["temperature", "humidity", "precip_mm",
              "wind_speed", "uv_index", "aqi"]:
        std = old[m].std()
        if std > 0:
            score = abs(live[m].mean() - old[m].mean()) / std
            if score > DATA_LIMIT:
                events.append((m, "data", score, DATA_LIMIT))
    return events


def model_drift(fs, registry, data):
    ledger = fs.get_feature_group("forecast_ledger", version=1).read()
    recent = data["event_id"].max() - 72 * 3600
    ledger = ledger[ledger["forecast_time"] > recent]
    ledger = ledger.sort_values("made_at").drop_duplicates(
        ["forecast_time", "metric"], keep="last")
    joined = ledger.merge(data, left_on="forecast_time", right_on="event_id")

    names = {"temperature": "temperature", "humidity": "humidity",
             "precip_mm": "precip_mm", "rain_probability": "rain",
             "wind_speed": "wind_speed", "uv_index": "uv_index",
             "aqi": "aqi"}
    events = []
    for metric, target in names.items():
        rows = joined[joined["metric"] == metric]
        if len(rows) < 24:
            continue  # not enough forecasts to judge yet
        predicted = rows["value"]
        if metric == "rain_probability":
            predicted = predicted / 100
        rmse = np.sqrt(((predicted - rows[target]) ** 2).mean())
        usual = min(m.training_metrics["rmse"]
                    for m in registry.get_models(f"weather_{target}"))
        score = rmse / usual
        if score > MODEL_LIMIT:
            events.append((metric, "model", score, MODEL_LIMIT))
    return events


def triggered_today(fs):
    try:
        log = fs.get_feature_group("drift_log", version=1).read()
    except Exception:  # no log yet
        return False
    recent = log[log["logged_at"] > time.time() - 86400]
    return recent["action"].str.startswith("retraining").any()


def respond(fs, events):
    token = os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPOSITORY")
    if not token:
        return "logged only (not on GitHub)"
    if triggered_today(fs):
        return "logged only (already handled today)"

    url = f"https://api.github.com/repos/{repo}"
    headers = {"Authorization": f"Bearer {token}"}
    body = "\n".join(f"- {m}: {kind} drift, score {s:.2f} (limit {limit})"
                     for m, kind, s, limit in events)
    try:
        requests.post(f"{url}/actions/workflows/daily.yml/dispatches",
                      headers=headers, json={"ref": "main"},
                      timeout=30).raise_for_status()
        requests.post(f"{url}/issues", headers=headers,
                      json={"title": "Drift detected", "body": body},
                      timeout=30).raise_for_status()
    except requests.RequestException as e:
        return f"failed to respond: {type(e).__name__}"
    return "retraining triggered and team alerted"


def make_drift_agent(fs, registry):
    def drift_agent(state):
        data = fs.get_feature_group("weather_features", version=3).read()
        events = data_drift(data) + model_drift(fs, registry, data)
        if not events:
            return {"drift": []}

        action = respond(fs, events)
        now = int(time.time())
        rows = [{"logged_at": now, "metric": m, "drift_type": kind,
                 "score": float(s), "threshold": float(limit),
                 "action": action}
                for m, kind, s, limit in events]
        save(fs, "drift_log", ["logged_at", "metric", "drift_type"], rows)
        return {"drift": rows}

    return drift_agent