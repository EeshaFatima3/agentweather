import os
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn

from features import TARGETS, add_targets

torch.manual_seed(42)
WINDOW = 48  # hours of history the model sees

data = pd.read_csv("features.csv", parse_dates=["timestamp"])
data = add_targets(data).dropna().reset_index(drop=True)
inputs = [c for c in data.columns
          if c != "timestamp" and not c.startswith("target_")]
target_cols = [f"target_{t}" for t in TARGETS]

split = int(len(data) * 0.8)  # same test period as the other models
rows = np.arange(WINDOW - 1, split - 24)
cut = int(len(rows) * 0.9)
fit_rows, tune_rows = rows[:cut - 24], rows[cut:]
test_rows = np.arange(split, len(data))

# Scale using training data only
X = data[inputs].to_numpy("float32")
y = data[target_cols].to_numpy("float32")
x_mean, x_std = X[fit_rows].mean(0), X[fit_rows].std(0) + 1e-8
y_mean, y_std = y[fit_rows].mean(0), y[fit_rows].std(0) + 1e-8
X = torch.tensor((X - x_mean) / x_std)
Y = torch.tensor((y - y_mean) / y_std)
offsets = torch.arange(-WINDOW + 1, 1)


def windows(idx):
    return X[torch.as_tensor(idx)[:, None] + offsets]


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(len(inputs), 64, batch_first=True)
        self.out = nn.Linear(64, len(TARGETS))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.out(h[:, -1])


model = Forecaster()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()
best, waited = float("inf"), 0
os.makedirs("models", exist_ok=True)
joblib.dump({"inputs": inputs, "x_mean": x_mean, "x_std": x_std,
             "y_mean": y_mean, "y_std": y_std}, "models/lstm_info.joblib")

for epoch in range(1, 31):
    model.train()
    order = fit_rows[torch.randperm(len(fit_rows)).numpy()]
    for i in range(0, len(order), 128):
        batch = order[i:i + 128]
        optimizer.zero_grad()
        loss_fn(model(windows(batch)), Y[batch]).backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        tune_loss = loss_fn(model(windows(tune_rows)), Y[tune_rows]).item()
    print(f"Epoch {epoch}: {tune_loss:.4f}")

    if tune_loss < best:
        best, waited = tune_loss, 0
        torch.save(model.state_dict(), "models/lstm.pt")
    else:
        waited += 1
        if waited == 5:
            break

model.load_state_dict(torch.load("models/lstm.pt"))
model.eval()
with torch.no_grad():
    predicted = model(windows(test_rows)).numpy() * y_std + y_mean

results = []
for i, target in enumerate(TARGETS):
    p = predicted[:, i]
    if target not in ["temperature", "wind_sin", "wind_cos"]:
        p = p.clip(min=0)
    actual = y[test_rows, i]
    results.append({
        "target": target,
        "model": "lstm",
        "RMSE": np.sqrt(mean_squared_error(actual, p)),
        "MAE": mean_absolute_error(actual, p),
        "R2": r2_score(actual, p),
    })

new = pd.DataFrame(results).round(3)
old = pd.read_csv("metrics.csv")
old = old[old["model"] != "lstm"]
pd.concat([old, new]).to_csv("metrics.csv", index=False)
print(new.to_string(index=False))