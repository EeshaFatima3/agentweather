import pandas as pd

from upload import get_feature_group

df = get_feature_group().read()
df["timestamp"] = pd.to_datetime(df.pop("event_id"), unit="s", utc=True)
df = df.sort_values("timestamp")
df.to_csv("features.csv", index=False)
print("Downloaded rows:", len(df), "latest:", df["timestamp"].max())