#!/usr/bin/env python3
"""Baseline 2: Historical Average (time-of-day / weekend-vs-weekday).

For each sensor, predicts the average observed speed at the same
5-minute time-of-day and weekday/weekend combination using training data.

Outputs
    historical_average_validation_mae.csv   horizon, MAE  (overall, h01..h12)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from starter_code.load_data import load_split
from starter_code.evaluate_validation import evaluate_predictions


# Paths and constants

BASELINE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASELINE_DIR / "results"

INTERVAL = np.timedelta64(5, "m")
FORECAST_HORIZON = 12


# Timestamp utilities

def _step_offsets(n_steps: int, sign: int) -> np.ndarray:
    """Create 5-minute offsets for history or future steps."""
    if sign < 0:
        return np.arange(-(n_steps - 1), 1) * INTERVAL

    return np.arange(1, n_steps + 1) * INTERVAL


# Historical-average model

def build_lookup_table(
    train: dict
) -> tuple[pd.DataFrame, pd.Series]:
    """Build historical averages using training data only."""

    # Original traffic speeds are already stored in mph
    X = train["X"]
    Y = train["Y"]

    origins = train["timestamps"]
    sensor_ids = train["sensor_ids"]

    n, H, S = X.shape

    # Reconstruct timestamps for historical observations
    x_ts = (
        origins[:, None]
        + _step_offsets(H, sign=-1)[None, :]
    )

    # Reconstruct timestamps for future observations
    y_ts = (
        origins[:, None]
        + _step_offsets(
            FORECAST_HORIZON,
            sign=+1
        )[None, :]
    )

    # Combine historical and future training observations
    all_ts = np.concatenate([
        x_ts.reshape(-1),
        y_ts.reshape(-1)
    ])

    all_vals = np.concatenate([
        X.reshape(-1, S),
        Y.reshape(-1, S)
    ], axis=0)

    # Construct training traffic time series
    series = pd.DataFrame(
        all_vals,
        index=pd.to_datetime(all_ts),
        columns=sensor_ids
    )

    # Overlapping windows contain repeated timestamps.
    # Keep the first copy, following the baseline approach.
    series = (
        series[
            ~series.index.duplicated(keep="first")
        ]
        .sort_index()
    )

    # Time-of-day in minutes
    minute_of_day = (
        series.index.hour * 60
        + series.index.minute
    )

    # Weekday/weekend indicator
    is_weekend = series.index.dayofweek >= 5

    # Historical average for every
    # (weekday/weekend, time-of-day, sensor)
    lookup_table = series.groupby(
        [is_weekend, minute_of_day]
    ).mean()

    lookup_table.index.names = [
        "is_weekend",
        "minute_of_day"
    ]

    # Fallback if a particular bucket has no usable value
    fallback_mean = series.mean(axis=0)

    return lookup_table, fallback_mean


# Prediction

def predict_from_table(
    origins: np.ndarray,
    lookup_table: pd.DataFrame,
    fallback_mean: pd.Series
) -> np.ndarray:
    """Generate 12-step forecasts using historical averages."""

    n = len(origins)
    S = lookup_table.shape[1]

    preds = np.empty(
        (n, FORECAST_HORIZON, S),
        dtype=np.float32
    )

    # h01 through h12 = +5 through +60 minutes
    y_offsets = _step_offsets(
        FORECAST_HORIZON,
        sign=+1
    )

    for h in range(FORECAST_HORIZON):

        target_ts = pd.to_datetime(
            origins + y_offsets[h]
        )

        # Lookup key:
        # (weekday/weekend, minute-of-day)
        keys = list(zip(
            target_ts.dayofweek >= 5,
            target_ts.hour * 60
            + target_ts.minute
        ))

        rows = lookup_table.reindex(keys)

        # Use sensor-wide training mean when a bucket is missing
        rows = rows.fillna(fallback_mean)

        preds[:, h, :] = rows.to_numpy()

    return preds


# Main

def main() -> None:

    # Create output folder only when script is executed
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(
        "Baseline 2: Historical Average "
        "(time-of-day / weekend)\n"
    )

    # Training

    train = load_split("train")

    lookup_table, fallback_mean = (
        build_lookup_table(train)
    )

    print(
        f"Lookup table computed from the training split only: "
        f"{lookup_table.shape[0]} "
        "(weekend, minute-of-day) buckets"
    )

    # Validation

    val = load_split("validation")

    val_pred = predict_from_table(
        val["timestamps"],
        lookup_table,
        fallback_mean
    )

    print("\nValidation performance:")

    metrics = evaluate_predictions(
        val_pred
    )

    # Horizon-wise MAE: h01 through h12

    print("\nMAE by forecast horizon:")

    mae_rows = []

    for h in range(FORECAST_HORIZON):

        mask = val["valid_mask"]

        y_true_h = val["Y"][:, h, :][mask]
        y_pred_h = val_pred[:, h, :][mask]

        mae_h = np.mean(
            np.abs(
                y_true_h - y_pred_h
            )
        )

        mae_rows.append({
            "horizon": f"h{h + 1:02d}",
            "MAE": mae_h
        })

        print(
            f"h{h + 1:02d} "
            f"({(h + 1) * 5:2d} min): "
            f"{mae_h:.4f}"
        )

    # Add overall validation MAE as first row
    mae_rows.insert(
        0,
        {
            "horizon": "overall",
            "MAE": metrics["MAE"]
        }
    )

    # Save validation MAE for report/table/plot
    mae_path = (
        OUTPUT_DIR
        / "historical_average_validation_mae.csv"
    )

    pd.DataFrame(mae_rows).to_csv(
        mae_path,
        index=False
    )

    print(
        "\nSaved "
        "historical_average_validation_mae.csv"
    )

    # Save validation predictions
    np.savez_compressed(
        OUTPUT_DIR
        / "historical_average_validation_predictions.npz",
        predictions=val_pred
    )

    print(
        "Saved "
        "historical_average_validation_predictions.npz"
    )


if __name__ == "__main__":
    main()