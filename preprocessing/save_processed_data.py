from pathlib import Path
import numpy as np

from preprocessing.starter_preprocessing import prepare_data

# Load and preprocess the data
data = prepare_data()

# Create output folder
output_dir = Path("data") / "preprocessed"
output_dir.mkdir(parents=True, exist_ok=True)


def save_split(name):
    split = data[name]

    output = {
        "X": split["X"],
        "valid_mask": split["valid_mask"],
        "timestamps": split["timestamps"],
        "sample_id": split["sample_id"],
        "sensor_ids": split["sensor_ids"],
    }

    if "Y_mph" in split:
        output["Y_mph"] = split["Y_mph"]
        output["Y_scaled"] = split["Y_scaled"]

    path = output_dir / f"{name}_processed.npz"

    np.savez_compressed(path, **output)

    print(f"Saved {path}")


def save_scaler():
    scaler = data["scaler"]

    path = output_dir / "scaler.npz"

    np.savez_compressed(
        path,
        center=scaler.center,
        scale=scaler.scale,
    )

    print(f"Saved {path}")


save_split("train")
save_split("validation")
save_split("test")

save_scaler()