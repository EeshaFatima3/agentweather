import time

import numpy as np
import pandas as pd

from alerts import call_llm, save


def summarise(forecasts):
    df = pd.DataFrame(forecasts)
    table = df.pivot(index="forecast_time", columns="metric", values="value")
    angle = np.radians(table["wind_deg"])
    direction = np.degrees(np.arctan2(np.sin(angle).mean(),
                                      np.cos(angle).mean())) % 360
    names = ["north", "north-east", "east", "south-east",
             "south", "south-west", "west", "north-west"]
    return (
        f"Temperature {table['temperature'].min():.0f} to {table['temperature'].max():.0f} C; "
        f"relative humidity {table['humidity'].min():.0f} to {table['humidity'].max():.0f}%; "
        f"total rain {table['precip_mm'].sum():.1f} mm, highest rain chance {table['rain_probability'].max():.0f}%; "
        f"highest UV index {table['uv_index'].max():.0f}; "
        f"US AQI {table['aqi'].min():.0f} to {table['aqi'].max():.0f}; "
        f"wind up to {table['wind_speed'].max():.1f} m/s, mostly from the {names[int((direction + 22.5) // 45) % 8]}"
    )


def last_report(fs):
    try:
        old = fs.get_feature_group("weather_reports", version=1).read()
        return old.sort_values("created_at").iloc[-1]
    except Exception:  # no report saved yet
        return None


def make_report_agent(fs):
    def report_agent(state):
        now = int(time.time())
        kinds = {h.split(",")[0] for h in state["hazards"]}
        last = last_report(fs)
        if last is not None:
            # Day number in Karachi time (UTC+5)
            same_day = (now + 18000) // 86400 == (int(last["created_at"]) + 18000) // 86400
            new_alert = kinds - set(str(last["hazards"]).split("|"))
            if same_day and not new_alert:
                return {"report": "Skipped: already written today, no new alert."}

        facts = summarise(state["forecasts"])
        warnings = "; ".join(state["hazards"]) or "none"
        prompt = (
            "Write a short news-style weather report for Karachi covering "
            "the next 24 hours. Use only these facts: " + facts +
            ". Hazards: " + warnings +
            ". Do not add numbers or risks that are not given, and do not "
            "explain why anything is happening. "
            "Reply in JSON with the keys headline, report. "
            "The report is one paragraph of at most 120 words."
        )
        result = call_llm(fs, prompt, agent="weather_report",
                          keys=["headline", "report"])
        if result is None:  # fallback without the LLM
            result = {"headline": "Karachi: next 24 hours",
                      "report": f"{facts}. Hazards: {warnings}."}

        save(fs, "weather_reports", ["created_at"], [{
            "created_at": now, "headline": result["headline"],
            "report": result["report"],
            "hazards": "|".join(sorted(kinds)) or "none",
        }])
        return {"report": f"{result['headline']}\n\n{result['report']}"}

    return report_agent