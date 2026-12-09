"""
Linear Regression baseline - CS549 METR-LA traffic forecasting.

Outputs
    linear_regression_validation_predictions.npz   key 'predictions' [N_val, 12, 207]
    linear_regression_validation_mae.csv           horizon, MAE  (overall, h01..h12)

Model: one pooled multi-output linear regression shared by all 207 sensors.
       features = sensor's previous 12 scaled speeds, targets = next 12 scaled speeds.
       Rows with valid_mask == False are excluded from training and metrics.
"""

import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from preprocessing.starter_preprocessing import prepare_data
from starter_code.evaluate_validation import evaluate_predictions

H = 12
HERE = os.path.dirname(os.path.abspath(__file__))


def input_rows(d):
    X = d["X"]                                        # [N, 12, S], IQR-scaled
    return X.transpose(0, 2, 1).reshape(-1, X.shape[1])


def predict_tensor(model, d):
    """Predict scaled values with shape [N, 12, S]."""
    N, _, S = d["X"].shape
    Xr = input_rows(d)
    out = model.predict(Xr)
    return out.reshape(N, S, H).transpose(0, 2, 1)


def mae_table(Y, P, valid_mask):
    m = np.repeat(valid_mask[:, None, :], H, 1).astype(bool) & np.isfinite(Y) & np.isfinite(P)
    rows = [("overall", np.abs(P[m] - Y[m]).mean())]

    for h in range(H):
        mh = m[:, h, :]
        rows.append((f"h{h + 1:02d}", np.abs(P[:, h][mh] - Y[:, h][mh]).mean()))

    return pd.DataFrame(rows, columns=["horizon", "MAE"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "results"))
    ap.add_argument("--ridge", type=float, default=0.0, help="alpha > 0 uses Ridge")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    data = prepare_data()
    train = data["train"]
    val = data["validation"]
    scaler = data["scaler"]

    # ---- train -------------------------------------------------------------
    Xr = input_rows(train)
    Yr = train["Y_scaled"].transpose(0, 2, 1).reshape(-1, H)

    keep = train["valid_mask"].reshape(-1).astype(bool)

    print(f"Training rows: {keep.sum():,}")

    model = (Ridge(alpha=a.ridge) if a.ridge > 0 else LinearRegression()).fit(Xr[keep], Yr[keep])

    # ---- predict -----------------------------------------------------------
    P_val_scaled = predict_tensor(model, val)
    P_val = scaler.inverse_transform(P_val_scaled)

    # ---- validation metrics ------------------------------------------------
    print("\nValidation performance:")
    evaluate_predictions(P_val)

    table = mae_table(val["Y_mph"], P_val, val["valid_mask"])
    print("\nMAE by forecast horizon:")
    print(table.to_string(index=False))

    # ---- save results ------------------------------------------------------
    np.savez_compressed(os.path.join(a.out_dir, "linear_regression_validation_predictions.npz"), predictions=P_val,)

    table.to_csv(os.path.join(a.out_dir, "linear_regression_validation_mae.csv"), index=False,)

    print(f"\nSaved validation results to {a.out_dir}")


if __name__ == "__main__":
    main()