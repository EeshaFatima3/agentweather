import os
from datetime import datetime, timezone
import time
import requests
from dotenv import load_dotenv

from aqi import us_aqi

load_dotenv()

LAT, LON = 24.86, 67.01
OW_KEY = os.getenv("OPENWEATHER_KEY")


def get_json(url, params, tries=5):
    for attempt in range(1, tries + 1):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
            problem = f"status {r.status_code}"
            if r.status_code < 500 and r.status_code != 429:
                break  # retrying won't fix a bad key or request
        except (requests.Timeout, requests.ConnectionError) as e:
            problem = type(e).__name__  # keeps the key out of the message
        if attempt < tries:
            print(f"Attempt {attempt} failed ({problem}), retrying...")
            time.sleep(5 * attempt)
    raise RuntimeError(f"Request failed: {problem}")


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
        "aqi": us_aqi(pollution["pm2_5"], pollution["pm10"]),
    }


if __name__ == "__main__":
    for name, value in fetch_row().items():
        print(f"{name:18} {value}")