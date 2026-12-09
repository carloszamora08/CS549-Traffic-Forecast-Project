from __future__ import annotations

import csv
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path("/content/CS549-Traffic-Forecast-Project")
MODEL_DIR = ROOT / "models"
RESULTS = ROOT / "models" / "tcn_custom_results"
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODEL_DIR))

from tcn_model_custom import GraphTemporalConvNet, build_graph  # noqa: E402
from starter_code.create_submission import build_submission  # noqa: E402

SEED = 42
BATCH_SIZE = 256
EPOCHS = 25
PATIENCE = 6
HIDDEN = 96
LEARNING_RATE = 2e-3

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DATA = ROOT / "data"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)


def load(name):
    return dict(np.load(DATA / f"{name}.npz", allow_pickle=False))


def fit_scaler(x, valid):
    z = x.astype(np.float64, copy=True)
    mask = np.repeat(valid[:, None, :], z.shape[1], axis=1)
    z[~mask] = np.nan
    center = np.nanmedian(z, axis=(0, 1))
    q25 = np.nanpercentile(z, 25, axis=(0, 1))
    q75 = np.nanpercentile(z, 75, axis=(0, 1))
    center = np.nan_to_num(center, nan=0.0)
    scale = np.nan_to_num(q75 - q25, nan=1.0)
    scale = np.maximum(scale, 1.0)
    return center.astype(np.float32), scale.astype(np.float32)


def make_future_time_features(timestamps):
    offsets = (np.arange(1, 13, dtype=np.int64) * 5).astype("timedelta64[m]")
    future = timestamps.astype("datetime64[m]")[:, None] + offsets[None, :]
    dt = pd.to_datetime(future.reshape(-1))
    minute = (dt.hour.to_numpy() * 60 + dt.minute.to_numpy()).astype(np.float32)
    dow = dt.dayofweek.to_numpy().astype(np.float32)
    features = np.column_stack([
        np.sin(2 * np.pi * minute / 1440.0),
        np.cos(2 * np.pi * minute / 1440.0),
        np.sin(2 * np.pi * dow / 7.0),
        np.cos(2 * np.pi * dow / 7.0),
        (dow >= 5).astype(np.float32),
    ])
    return features.reshape(-1, 12, 5).astype(np.float32)


def prepare(part, center, scale, has_y):
    x = part["X"].astype(np.float32, copy=True)
    x[~np.isfinite(x)] = np.broadcast_to(center[None, None, :], x.shape)[~np.isfinite(x)]
    x = (x - center[None, None, :]) / scale[None, None, :]
    if not has_y:
        return x
    y_mph = part["Y"].astype(np.float32, copy=True)
    y_scaled = (np.nan_to_num(y_mph, nan=0.0) - center[None, None, :]) / scale[None, None, :]
    return x.astype(np.float32), y_scaled.astype(np.float32), y_mph, part["valid_mask"].astype(bool)


def masked_mae_mph(pred_scaled, y_mph, valid, center_t, scale_t):
    pred_mph = pred_scaled * scale_t + center_t
    mask = valid.unsqueeze(1).expand_as(y_mph)
    err = (pred_mph[mask] - y_mph[mask]).abs()
    return err.mean(), err.sum().item(), mask.sum().item()


def predict(model, x, future_time, center, scale):
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x), BATCH_SIZE):
            xb = torch.from_numpy(x[start:start + BATCH_SIZE]).to(DEVICE)
            tb = torch.from_numpy(future_time[start:start + BATCH_SIZE]).to(DEVICE)
            outputs.append(model(xb, tb).cpu().numpy())
    return np.concatenate(outputs) * scale[None, None, :] + center[None, None, :]


train = load("train")
val = load("validation")
test = load("test_features")
center, scale = fit_scaler(train["X"], train["valid_mask"])

Xtr, Ytr_s, Ytr_mph, Vtr = prepare(train, center, scale, True)
Xva, Yva_s, Yva_mph, Vva = prepare(val, center, scale, True)
Xte = prepare(test, center, scale, False)
Ftr = make_future_time_features(train["timestamps"])
Fva = make_future_time_features(val["timestamps"])
Fte = make_future_time_features(test["timestamps"])

train_ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ftr), torch.from_numpy(Ytr_s), torch.from_numpy(Ytr_mph), torch.from_numpy(Vtr))
val_ds = TensorDataset(torch.from_numpy(Xva), torch.from_numpy(Fva), torch.from_numpy(Yva_mph), torch.from_numpy(Vva))
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

adjacency = build_graph(DATA / "sensor_metadata.csv", k=8)
model = GraphTemporalConvNet(adjacency, hidden=HIDDEN).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
center_t = torch.tensor(center, device=DEVICE)
scale_t = torch.tensor(scale, device=DEVICE)

best = float("inf")
bad_epochs = 0
log = []

for epoch in range(1, EPOCHS + 1):
    model.train()
    train_sum = train_count = 0.0
    for xb, tb, ysb, ymb, vb in train_loader:
        xb, tb, ysb, ymb, vb = xb.to(DEVICE), tb.to(DEVICE), ysb.to(DEVICE), ymb.to(DEVICE), vb.to(DEVICE)
        pred = model(xb, tb)
        loss, total, count = masked_mae_mph(pred, ymb, vb, center_t, scale_t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        train_sum += total
        train_count += count

    model.eval()
    val_sum = val_count = 0.0
    with torch.no_grad():
        for xb, tb, ymb, vb in val_loader:
            xb, tb, ymb, vb = xb.to(DEVICE), tb.to(DEVICE), ymb.to(DEVICE), vb.to(DEVICE)
            pred = model(xb, tb)
            _, total, count = masked_mae_mph(pred, ymb, vb, center_t, scale_t)
            val_sum += total
            val_count += count

    train_mae = train_sum / train_count
    val_mae = val_sum / val_count
    scheduler.step(val_mae)
    lr = optimizer.param_groups[0]["lr"]
    log.append((epoch, train_mae, val_mae, lr))
    print(f"Epoch {epoch:02d} | train MAE {train_mae:.4f} | val MAE {val_mae:.4f} | lr {lr:.2e}", flush=True)

    if val_mae < best:
        best, bad_epochs = val_mae, 0
        torch.save({"model": model.state_dict(), "center": center, "scale": scale}, RESULTS / "tcn_custom_best.pt")
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print("Early stopping.")
            break

with open(RESULTS / "tcn_training_log.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_mae_mph", "validation_mae_mph", "learning_rate"])
    writer.writerows(log)

checkpoint = torch.load(RESULTS / "tcn_custom_best.pt", map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint["model"])
val_predictions = predict(model, Xva, Fva, center, scale)
mask3 = np.repeat(Vva[:, None, :], val_predictions.shape[1], axis=1)
errors = np.abs(val_predictions - Yva_mph)
print(f"BEST TEMPORAL MODEL VALIDATION MAE: {errors[mask3].mean():.6f}")

with open(RESULTS / "tcn_validation_mae.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["horizon", "MAE"])
    writer.writerow(["overall", errors[mask3].mean()])
    for h in range(errors.shape[1]):
        writer.writerow([f"h{h + 1:02d}", errors[:, h, :][Vva].mean()])

test_predictions = predict(model, Xte, Fte, center, scale)
build_submission(test_predictions, RESULTS / "tcn_custom_submission.csv")
print("Saved:", RESULTS / "tcn_custom_best.pt")
print("Saved:", RESULTS / "tcn_custom_submission.csv")
