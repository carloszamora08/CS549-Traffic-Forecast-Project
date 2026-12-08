import csv, random
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from gru_seq2seq import (GRUSeq2Seq, RESULTS_DIR, get_scaler,
                         get_device, load_split)

BATCH_SIZE = 64
EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-5
PATIENCE = 10
TF_START = 0.5   # teacher forcing ratio decays linearly to 0
SEED = 42

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
device = get_device()
print("GRU Seq2Seq Training | Device:", device)

Xtr, Ytr_scaled, Ytr, Vtr = load_split("train")
Xva, Yva_scaled, Yva, Vva = load_split("validation")
scaler = get_scaler()
center_t = torch.tensor(scaler.center, device=device)
scale_t = torch.tensor(scaler.scale, device=device)
print("Train:", Xtr.shape, "Validation:", Xva.shape)


def make_loader(X, Y_scaled, Y, V, shuffle):
    ds = TensorDataset(torch.tensor(X), torch.tensor(Y_scaled),
                       torch.tensor(Y), torch.tensor(V))
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


train_loader = make_loader(Xtr, Ytr_scaled, Ytr, Vtr, True)
val_loader = make_loader(Xva, Yva_scaled, Yva, Vva, False)

model = GRUSeq2Seq().to(device)
opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)


def masked_mae_mph(pred_n, y_mph, valid):
    pred_mph = pred_n * scale_t + center_t
    m = valid.unsqueeze(1).expand_as(y_mph)
    err = (pred_mph[m] - y_mph[m]).abs()
    return err.mean(), err.sum().item(), m.sum().item()


best, bad, log = float("inf"), 0, []
for epoch in range(1, EPOCHS + 1):
    tf = TF_START * max(0.0, 1.0 - (epoch - 1) / (EPOCHS * 0.5))
    model.train()
    tot, cnt = 0.0, 0.0
    for X, Y_scaled, Y, V in train_loader:
        X, Y_scaled, Y, V = X.to(device), Y_scaled.to(device), Y.to(device), V.to(device)
        pred = model(X, Y_scaled, V, tf)
        loss, s, c = masked_mae_mph(pred, Y, V)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        tot += s; cnt += c
    train_mae = tot / cnt

    model.eval()
    tot, cnt = 0.0, 0.0
    with torch.no_grad():
        for X, _, Y, V in val_loader:
            X, Y, V = X.to(device), Y.to(device), V.to(device)
            pred = model(X)
            _, s, c = masked_mae_mph(pred, Y, V)
            tot += s; cnt += c
    val_mae = tot / cnt
    sched.step(val_mae)
    log.append((epoch, train_mae, val_mae, opt.param_groups[0]["lr"]))
    print(f"Epoch {epoch:02d} | tf {tf:.2f} | Train MAE {train_mae:.4f} mph | "
          f"Val MAE {val_mae:.4f} mph | lr {opt.param_groups[0]['lr']:.1e}")
    if val_mae < best:
        best, bad = val_mae, 0
        torch.save(model.state_dict(), RESULTS_DIR / "best_gru_seq2seq.pt")
    else:
        bad += 1
        if bad >= PATIENCE:
            print("Early stopping.")
            break

with open(RESULTS_DIR / "gru_training_log.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["epoch", "train_mae_mph", "val_mae_mph", "lr"]); w.writerows(log)
print(f"\nBest validation MAE: {best:.4f} mph")