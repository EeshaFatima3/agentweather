import pandas as pd

from aqi import us_aqi
from features import build_features
from fetch import LAT, LON, get_json
from upload import get_feature_group, prepare


def recent(url, variables, **extra):
    data = get_json(url, {
        "latitude": LAT, "longitude": LON, "hourly": ",".join(variables),
        "past_days": 14, "forecast_days": 1, **extra,
    })
    df = pd.DataFrame(data["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
    return df


weather = recent(
    "https://api.open-meteo.com/v1/forecast",
    ["temperature_2m", "relative_humidity_2m", "precipitation",
     "wind_speed_10m", "wind_direction_10m"],
    wind_speed_unit="ms",
).rename(columns={
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "precip_mm",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_deg",
})

air = recent("https://air-quality-api.open-meteo.com/v1/air-quality",
             ["pm2_5", "pm10", "uv_index"])

df = weather.merge(air, on="timestamp", how="left")
df = df[df["timestamp"] <= pd.Timestamp.now(tz="UTC")].copy()

# Imputation: fill gaps of up to 3 hours from the neighbouring values
cols = df.columns.drop("timestamp")
df[cols] = df[cols].astype("float64").interpolate(limit=3)
df = df.dropna()
df["aqi"] = [us_aqi(a, b) for a, b in zip(df["pm2_5"], df["pm10"])]

features = build_features(df)
import time

for attempt in range(1, 4):
    try:
        get_feature_group().insert(prepare(features))
        break
    except Exception as e:
        if attempt == 3:
            raise
        print(f"Upload attempt {attempt} failed ({type(e).__name__}), retrying...")
        time.sleep(30 * attempt)

print("Sent rows:", len(features), "latest:", features["timestamp"].max())