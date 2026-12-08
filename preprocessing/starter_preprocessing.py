"""Starter preprocessing pipeline for the traffic-speed forecasting project.

The pipeline keeps the released train/validation split, fits all statistics on
training data only, preserves missingness indicators, and excludes invalid
sensor windows from training/scoring.

Example:
    from starter_preprocessing import prepare_data
    data = prepare_data()
    X_train = data["train"]["X"]
    y_train = data["train"]["Y_scaled"]
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from starter_code.load_data import DATA_DIR, load_split


@dataclass
class SensorScaler:
    """Per-sensor robust scaling parameters learned from training inputs."""

    center: np.ndarray       # [num_sensors], training median in mph
    scale: np.ndarray        # [num_sensors], training IQR, at least 1 mph

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.center[None, None, :]) / self.scale[None, None, :]

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return values * self.scale[None, None, :] + self.center[None, None, :]


def fit_scaler(train_x: np.ndarray, train_valid_mask: np.ndarray) -> SensorScaler:
    """Fit robust per-sensor scaling using valid training history only."""
    x = train_x.astype(np.float64, copy=True)
    mask = np.repeat(train_valid_mask[:, None, :], x.shape[1], axis=1)
    x[~mask] = np.nan

    center = np.nanmedian(x, axis=(0, 1))
    q25 = np.nanpercentile(x, 25, axis=(0, 1))
    q75 = np.nanpercentile(x, 75, axis=(0, 1))
    scale = q75 - q25

    # A constant or nearly constant sensor should not cause division by zero.
    center = np.nan_to_num(center, nan=0.0)
    scale = np.nan_to_num(scale, nan=1.0, posinf=1.0, neginf=1.0)
    scale = np.maximum(scale, 1.0)

    return SensorScaler(center=center.astype(np.float32), scale=scale.astype(np.float32))


def impute_history(x: np.ndarray, valid_mask: np.ndarray, scaler: SensorScaler) -> tuple[np.ndarray, np.ndarray]:
    """Impute invalid history values and return (imputed_x, missing_indicator).

    Invalid windows are still imputed so a neural network receives finite input,
    but the returned valid_mask must be used to exclude those windows from loss.
    """
    x = x.astype(np.float32, copy=True)
    missing = (~np.isfinite(x)).astype(np.float32)
    invalid_window = (~np.repeat(valid_mask[:, None, :], x.shape[1], axis=1)).astype(np.float32)
    missing = np.maximum(missing, invalid_window)

    # Fill missing values with the training median for each sensor.
    fill = scaler.center[None, None, :]
    x[~np.isfinite(x)] = np.broadcast_to(fill, x.shape)[~np.isfinite(x)]

    return x, missing


# OPTIONAL FEATURE ENGINEERING
#
# These functions are being kept for possible later experiments, but are not
# currently used by the base GRU/DCRNN preprocessing pipeline.


def time_features(timestamps: np.ndarray) -> np.ndarray:
    """Create cyclical calendar features from forecast-origin timestamps.

    Output columns are sin/cos for time of day and day of week, plus a weekend
    indicator. These are known at prediction time and therefore do not leak Y.
    """
    ts = pd.to_datetime(timestamps)
    minute_of_day = ts.hour.to_numpy() * 60 + ts.minute.to_numpy()
    day_of_week = ts.dayofweek.to_numpy()
    return np.column_stack([
        np.sin(2 * np.pi * minute_of_day / 1440),
        np.cos(2 * np.pi * minute_of_day / 1440),
        np.sin(2 * np.pi * day_of_week / 7),
        np.cos(2 * np.pi * day_of_week / 7),
        (day_of_week >= 5).astype(np.float32),
    ]).astype(np.float32)


def engineer_features(x_scaled: np.ndarray, missing: np.ndarray, timestamps: np.ndarray,
                       metadata: pd.DataFrame | None = None) -> dict[str, np.ndarray]:
    """Build optional engineered features while retaining sequence structure.

    These features are not currently used by the base models. They can be
    enabled later as a separate experiment.
    """
    last_speed = x_scaled[:, -1, :]
    mean_3 = x_scaled[:, -3:, :].mean(axis=1)
    mean_6 = x_scaled[:, -6:, :].mean(axis=1)
    std_6 = x_scaled[:, -6:, :].std(axis=1)
    trend_3 = x_scaled[:, -1, :] - x_scaled[:, -4, :]

    features = {
        "history": x_scaled,
        "missing_history": missing,
        "last_speed": last_speed,
        "mean_last_3": mean_3,
        "mean_last_6": mean_6,
        "std_last_6": std_6,
        "trend_last_15min": trend_3,
        "time": time_features(timestamps),
    }
    if metadata is not None:
        features["sensor_coordinates"] = metadata[["latitude", "longitude"]].to_numpy(dtype=np.float32)
    return features


def prepare_data() -> dict[str, object]:
    """Run loading, cleaning, and normalization."""
    raw = {
        "train": load_split("train"),
        "validation": load_split("validation"),
        "test": load_split("test_features"),
    }

    metadata = pd.read_csv(DATA_DIR / "sensor_metadata.csv")

    scaler = fit_scaler(raw["train"]["X"], raw["train"]["valid_mask"])
    processed = {}

    for split in ("train", "validation", "test"):
        part = raw[split]
        x_imputed, missing = impute_history(part["X"], part["valid_mask"], scaler)
        x_scaled = scaler.transform(x_imputed)

        item = {
            "X": x_scaled.astype(np.float32),
            "valid_mask": part["valid_mask"],
            "timestamps": part["timestamps"],
            "sample_id": part["sample_id"],
            "sensor_ids": part["sensor_ids"],

            # Optional engineered features.
            # Uncomment later if we explicitly test them as a model improvement.
            # "features": engineer_features(
            #     x_scaled,
            #     missing,
            #     part["timestamps"],
            #     metadata,
            # ),
        }

        if "Y" in part:
            # Targets are kept in original mph for evaluation.
            y = part["Y"].astype(np.float32, copy=True)
            item["Y_mph"] = y

            # Normalized target for neural-network training.
            y_scaled = scaler.transform(y)
            y_scaled = np.nan_to_num(y_scaled, nan=0.0, posinf=0.0, neginf=0.0)
            item["Y_scaled"] = y_scaled.astype(np.float32)

        processed[split] = item

    processed["scaler"] = scaler
    processed["metadata"] = metadata

    return processed


if __name__ == "__main__":
    data = prepare_data()
    for name in ("train", "validation", "test"):
        item = data[name]
        print(f"{name:10s} X={item['X'].shape}, valid={item['valid_mask'].mean():.3%}")
    print("Per-sensor robust scaling completed successfully.")