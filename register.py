import shutil
import tempfile

import pandas as pd
from hopsworks.client.exceptions import RestAPIError

from upload import get_project

metrics = pd.read_csv("metrics.csv")
metrics = metrics[metrics["model"] != "baseline"]
best = metrics.loc[metrics.groupby("target")["RMSE"].idxmin()]

registry = get_project().get_model_registry()

for row in best.itertuples():
    name = f"weather_{row.target}"
    try:
        old = registry.get_models(name) or []
    except RestAPIError:
        old = []
    scores = [m.training_metrics["rmse"] for m in old]
    if scores and row.RMSE >= min(scores):
        print("Keeping current model for", row.target)
        continue

    files = {
        "random_forest": [f"models/rf_{row.target}.joblib"],
        "sarimax": [f"models/sarimax_{row.target}.joblib"],
        "lstm": ["models/lstm.pt", "models/lstm_info.joblib"],
    }[row.model]

    with tempfile.TemporaryDirectory() as folder:
        for f in files:
            shutil.copy(f, folder)
        registry.python.create_model(
            name=name,
            metrics={"rmse": row.RMSE, "mae": row.MAE, "r2": row.R2},
            description=row.model,
        ).save(folder)
    print("Saved", row.target, row.model)