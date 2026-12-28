import os
from datetime import datetime, timezone

import requests
from dotenv import load_dotenv

load_dotenv()

LAT, LON = 24.86, 67.01
OW_KEY = os.getenv("OPENWEATHER_KEY")
AQ_TOKEN = os.getenv("AQICN_TOKEN")


def get_json(url, params):
    r = requests.get(url, params=params, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"Request failed with status {r.status_code}")
    return r.json()


def fetch_row():
    base = {"lat": LAT, "lon": LON, "appid": OW_KEY}

    weather = get_json(
        "https://api.openweathermap.org/data/2.5/weather",
        {**base, "units": "metric"},
    )
    pollution = get_json(
        "https://api.openweathermap.org/data/2.5/air_pollution",
        base,
    )["list"][0]["components"]

    aq = get_json(
        "https://api.waqi.info/feed/karachi/",
        {"token": AQ_TOKEN},
    )
    ok = aq["status"] == "ok"

    now = datetime.now(timezone.utc)
    return {
        "timestamp": now.replace(minute=0, second=0, microsecond=0).isoformat(),
        "temperature": weather["main"]["temp"],
        "humidity": weather["main"]["humidity"],
        "wind_speed": weather["wind"]["speed"],
        "wind_deg": weather["wind"].get("deg"),
        "precip_mm": weather.get("rain", {}).get("1h", 0.0),
        "pm2_5": pollution["pm2_5"],
        "pm10": pollution["pm10"],
        "aqi": aq["data"]["aqi"] if ok else None,
        "aqi_station_time": aq["data"]["time"]["s"] if ok else None,
    }


if __name__ == "__main__":
    for name, value in fetch_row().items():
        print(f"{name:18} {value}")