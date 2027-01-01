import json
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
MODEL = "openai/gpt-oss-20b"
AUDIENCES = ["general_public", "sensitive_groups", "outdoor_workers"]


def find_hazards(forecasts):
    df = pd.DataFrame(forecasts)
    high = df.groupby("metric")["value"].max()
    low = df.groupby("metric")["value"].min()
    hazards = []

    def check(condition, text):
        if condition:
            hazards.append(text)

    check(high["aqi"] > 150, f"Unhealthy air for everyone, AQI up to {high['aqi']:.0f}")
    check(100 < high["aqi"] <= 150, f"Air unhealthy for sensitive groups, AQI up to {high['aqi']:.0f}")
    check(high["temperature"] >= 35, f"Heat, up to {high['temperature']:.0f} C")
    check(low["temperature"] <= 10, f"Cold, down to {low['temperature']:.0f} C")
    check(high["humidity"] >= 80, f"Very humid, up to {high['humidity']:.0f}%")
    check(low["humidity"] <= 20, f"Dry air, relative humidity down to {low['humidity']:.0f}%")
    check(high["uv_index"] >= 6, f"High UV, index up to {high['uv_index']:.0f}")
    check(high["precip_mm"] >= 7.6, f"Heavy rain, up to {high['precip_mm']:.1f} mm/h")
    check(high["rain_probability"] >= 60, f"Rain likely, {high['rain_probability']:.0f}%")
    check(high["wind_speed"] >= 10, f"Strong wind, up to {high['wind_speed']:.0f} m/s")
    return hazards


def save(fs, name, key, rows, tries=5):
    for attempt in range(1, tries + 1):
        try:
            group = fs.get_or_create_feature_group(
                name=name, version=1, primary_key=key,
                time_travel_format="HUDI", stream=True,
            )
            group.insert(pd.DataFrame(rows))
            return
        except Exception as e:
            if attempt == tries:
                raise
            print(f"Saving {name} failed ({type(e).__name__}), retrying...")
            time.sleep(20 * attempt)

def call_llm(fs, prompt, agent="alert", keys=AUDIENCES):
    start = time.time()
    reply, status, error = "", "ok", "none"
    result = None
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {os.getenv('GROQ_KEY')}"},
            json={"model": MODEL,
                  "messages": [{"role": "user", "content": prompt}],
                  "response_format": {"type": "json_object"},
                  "reasoning_effort": "low",
                  "max_completion_tokens": 1500},
            timeout=60,
        )
        r.raise_for_status()
        reply = r.json()["choices"][0]["message"]["content"]
        parsed = json.loads(reply)
        result = {a: str(parsed[a]) for a in keys}
    except Exception as e:
        status, error = "failed", f"{type(e).__name__}: {e}"[:500]

    row = {"called_at": int(start * 1000), "agent": agent,
           "prompt": prompt, "response": reply or "none",
           "latency_s": round(time.time() - start, 2),
           "status": status, "error": error}
    save(fs, "agent_call_log", ["called_at", "agent"], [row])
    if status == "failed":
        save(fs, "failure_log", ["called_at", "agent"], [row])
    return result


def make_alert_agent(fs):
    def alert_agent(state):
        hazards = find_hazards(state["forecasts"])
        messages = None
        if hazards:
            prompt = (
                "Write short weather safety alerts for Karachi for the next "
                "24 hours. Use only these hazards: " + "; ".join(hazards) +
                ". Do not add measurements, terms or risks that are not in "
                "that list. Mention the hazards relevant to each audience, "
                "with simple advice. For poor air, advise less time and "
                "effort outdoors; never advise less indoor activity. "
                "Reply in JSON with the keys " +
                ", ".join(AUDIENCES) +
                ". Each value is one sentence of advice only; do not "
                "repeat the hazard list."
            )
            messages = call_llm(fs, prompt)
            if messages:
                facts = "; ".join(hazards)
                messages = {a: f"{facts}. {m}" for a, m in messages.items()}            
        if messages is None:  # fallback without the LLM
            text = ("Alerts: " + "; ".join(hazards) if hazards
                    else "No hazards expected in the next 24 hours.")
            messages = {a: text for a in AUDIENCES}

        now = int(time.time())
        rows = [{"created_at": now, "audience": a, "message": messages[a]}
                for a in AUDIENCES]
        save(fs, "alerts", ["created_at", "audience"], rows)
        return {"alerts": rows, "hazards": hazards}

    return alert_agent