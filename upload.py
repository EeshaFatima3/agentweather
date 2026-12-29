import os

import hopsworks
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def get_project():
    return hopsworks.login(
        project=os.getenv("HOPSWORKS_PROJECT"),
        host=os.getenv("HOPSWORKS_HOST"),
        port=443,
        api_key_value=os.getenv("HOPSWORKS_KEY"),
    )


def get_feature_group():
    return get_project().get_feature_store().get_or_create_feature_group(
        name="weather_features",
        version=2,
        description="Hourly weather and air quality features for Karachi",
        primary_key=["event_time"],
        event_time="event_time",
        time_travel_format="HUDI",
        stream=True,
    )

def prepare(df):
    df = df.rename(columns={"timestamp": "event_time"})
    numbers = df.columns.drop("event_time")
    # One number type everywhere, so later hourly inserts match
    df[numbers] = df[numbers].astype("float64")
    return df


if __name__ == "__main__":
    data = pd.read_csv("features.csv", parse_dates=["timestamp"])
    data = data.loc[:, ~data.columns.str.startswith("target_")]
    get_feature_group().insert(prepare(data))
    print("Uploaded rows:", len(data))