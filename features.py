import numpy as np
import pandas as pd

TARGETS = ["temperature", "humidity", "precip_mm", "rain", "wind_speed",
           "wind_sin", "wind_cos", "uv_index", "aqi"]


def build_features(df):
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["hour"] = df["timestamp"].dt.hour
    df["day"] = df["timestamp"].dt.day
    df["month"] = df["timestamp"].dt.month

    # Wind direction is a circle: 359 degrees is next to 0
    radians = np.radians(df["wind_deg"])
    df["wind_sin"] = np.sin(radians)
    df["wind_cos"] = np.cos(radians)
    df["rain"] = (df["precip_mm"] > 0).astype(int)

    for col in ["temperature", "humidity", "wind_speed", "pm2_5", "aqi"]:
        df[f"{col}_change"] = df[col].diff()
        df[f"{col}_avg24"] = df[col].rolling(24).mean()

    return df.dropna().reset_index(drop=True)


def add_targets(df):
    for col in TARGETS:
        df[f"target_{col}"] = df[col].shift(-24)
    return df


if __name__ == "__main__":
    history = pd.read_csv("history.csv", parse_dates=["timestamp"])
    data = add_targets(build_features(history))
    data.to_csv("features.csv", index=False)

    no_target = data["target_temperature"].isna().sum()
    print("Rows:", len(data))
    print("Rows with targets:", len(data) - no_target)
    print("Rows without targets:", no_target)