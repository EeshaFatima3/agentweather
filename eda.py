import os

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("history.csv", parse_dates=["timestamp"])
os.makedirs("eda", exist_ok=True)

metrics = ["temperature", "humidity", "precip_mm",
           "wind_speed", "wind_deg", "uv_index", "aqi"]

for m in metrics:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    df.set_index("timestamp")[m].resample("D").mean().plot(ax=axes[0])
    axes[0].set_title(f"{m}: daily average")
    df.groupby(df["timestamp"].dt.hour)[m].mean().plot(ax=axes[1])
    axes[1].set_title("average by hour (UTC)")
    df[m].plot.hist(bins=40, ax=axes[2])
    axes[2].set_title("distribution")
    fig.tight_layout()
    fig.savefig(f"eda/{m}.png", dpi=100)
    plt.close(fig)

df[metrics].describe().round(2).to_csv("eda/summary.csv")
print("Saved graphs in the eda folder")