from datetime import date, datetime, timedelta, timezone

import pandas as pd

from aqi import us_aqi
from fetch import LAT, LON, get_json

START = date(2025, 1, 1)
END = datetime.now(timezone.utc).date() - timedelta(days=7)


def open_meteo(url, variables, **extra):
    data = get_json(url, {
        "latitude": LAT, "longitude": LON,
        "start_date": START.isoformat(), "end_date": END.isoformat(),
        "hourly": ",".join(variables), **extra,
    })
    df = pd.DataFrame(data["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
    return df


weather = open_meteo(
    "https://archive-api.open-meteo.com/v1/archive",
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

air = open_meteo(
    "https://air-quality-api.open-meteo.com/v1/air-quality",
    ["pm2_5", "pm10", "uv_index"],
)
air["aqi"] = [
    us_aqi(a, b) if pd.notna(a) and pd.notna(b) else None
    for a, b in zip(air["pm2_5"], air["pm10"])
]

df = weather.merge(air, on="timestamp", how="left")
df.to_csv("history.csv", index=False)

print("Rows:", len(df))
print("Missing values:")
print(df.isna().sum())