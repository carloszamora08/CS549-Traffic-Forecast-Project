import csv
import numpy as np
import torch
from gru_seq2seq import GRUSeq2Seq, HORIZON, RESULTS_DIR, get_scaler, get_device, load_split
from starter_code.evaluate_validation import evaluate_predictions

device = get_device()
print("GRU Seq2Seq Evaluation | Device:", device)

scaler = get_scaler()
model = GRUSeq2Seq().to(device)
model.load_state_dict(torch.load(RESULTS_DIR / "best_gru_seq2seq.pt", map_location=device))
model.eval()

print("\nLearned last-value weights:")
for h, w in enumerate(model.skip.detach().cpu().numpy(), 1):
    print(f"h{h:02d} ({h * 5:2d} min): {w:.4f}")


def predict(X):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 128):
            xb = torch.tensor(X[i:i + 128]).to(device)
            out.append(model(xb).cpu().numpy())
    p = scaler.inverse_transform(np.concatenate(out))
    return p.astype(np.float32)


Xva, _, Yva, Vva = load_split("validation")
pv = predict(Xva)

# Full prediction tensor [N_val, 12, 207] in mph, used by evaluation/evaluate_all.py
np.savez_compressed(RESULTS_DIR / "gru_validation_predictions.npz", predictions=pv)

print("\nValidation performance:")
evaluate_predictions(pv)

m = np.broadcast_to(Vva[:, None, :], Yva.shape)
err = np.abs(pv - Yva)
per_h = [err[:, h, :][m[:, h, :]].mean() for h in range(HORIZON)]

for h, v in enumerate(per_h, 1):
    print(f"h{h:02d} ({h * 5:2d} min): {v:.4f}")

with open(RESULTS_DIR / "gru_validation_mae.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["horizon", "MAE"]); w.writerow(["overall", err[m].mean()])
    for h, v in enumerate(per_h, 1):
        w.writerow([f"h{h:02d}", v])