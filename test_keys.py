import os
import requests
from dotenv import load_dotenv

load_dotenv()

ow = requests.get(
    "https://api.openweathermap.org/data/2.5/weather",
    params={"lat": 24.86, "lon": 67.01, "units": "metric",
            "appid": os.getenv("OPENWEATHER_KEY")},
    timeout=30,
)
print("OpenWeather:", ow.status_code, ow.json())

aq = requests.get(
    "https://api.waqi.info/feed/karachi/",
    params={"token": os.getenv("AQICN_TOKEN")},
    timeout=30,
)
print("AQICN:", aq.status_code, aq.json())