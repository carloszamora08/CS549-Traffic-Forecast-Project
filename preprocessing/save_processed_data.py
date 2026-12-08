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

    np.savez_compressed(output_dir / f"{name}_processed.npz", **output)
    print(f"Saved {output_dir / f'{name}_processed.npz'}")


save_split("train")
save_split("validation")
save_split("test")