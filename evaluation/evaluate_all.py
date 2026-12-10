"""Score every model on the validation set. 

    Run as module (not script) from root dir: python -m evaluate.evaluate_all"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from starter_code.load_data import load_split
from evaluation.metrics import compute_all_metrics, mae

OUT = "evaluation/results/"

# Models with saved validation predictions (.npz, key 'predictions', [428, 12, 207] mph)
MODELS = {
    "Linear Regression": "models/baselines/results/linear_regression_validation_predictions.npz",
    "Historical Average": "models/baselines/results/historical_average_validation_predictions.npz",
    "GRU Seq2Seq": "models/gru/gru_training_results/gru_validation_predictions.npz",
}

# Models that only saved per-horizon MAE: included in the overall MAE and horizon results only
MAE_ONLY = {
    "DCRNN": "models/dcrnn/results/dcrnn_validation_mae.csv",
    "TCN": "models/tcn/results/tcn_validation_mae.csv",
}


def line_plot(table, x, xlabel, title, filename):
    plt.figure(figsize=(8, 4.5))
    for name, row in table.iterrows():
        plt.plot(x, row.values, marker="o", label=name)
    plt.xlabel(xlabel); plt.ylabel("MAE (mph)"); plt.title(title)
    plt.grid(alpha=0.3); plt.legend(loc="upper left", bbox_to_anchor=(1, 1)); plt.tight_layout()
    plt.savefig(OUT + filename, dpi=150); plt.close()


def main():
    # validation labels and the mask of cells to score
    val = load_split("validation")
    X, Y = val["X"], val["Y"]
    N, H, S = Y.shape
    mask = np.repeat(val["valid_mask"][:, None, :], H, axis=1)   # [N, H, S]

    # hour of day and weekend flag for every target time, shape [N, H, 1] (broadcasts over sensors)
    target_time = pd.DatetimeIndex((val["timestamps"][:, None] + np.arange(1, H + 1) * np.timedelta64(5, "m")).ravel())
    hour = target_time.hour.to_numpy().reshape(N, H, 1)
    weekend = (target_time.day_of_week.to_numpy() >= 5).reshape(N, H, 1)

    # predictions: persistence (last observed value) + every saved model
    preds = {"Persistence": np.repeat(X[:, -1:, :], H, axis=1)}
    for name, path in MODELS.items():
        preds[name] = np.load(path)["predictions"]

    # 1. overall MAE / RMSE / MAPE -----
    overall = pd.DataFrame({name: compute_all_metrics(Y[mask], P[mask]) for name, P in preds.items()}).T
    for minutes in (15, 30, 60):
        h = minutes // 5 - 1
        overall[f"MAE_{minutes}min"] = [mae(Y[:, h][mask[:, h]], P[:, h][mask[:, h]]) for P in preds.values()]
    mae_only = {name: pd.read_csv(path, index_col="horizon")["MAE"] for name, path in MAE_ONLY.items()}
    for name, m in mae_only.items():
        overall.loc[name, ["MAE", "MAE_15min", "MAE_30min", "MAE_60min"]] = m[["overall", "h03", "h06", "h12"]].values
    overall.to_csv(OUT + "model_comparison.csv", float_format="%.4f")
    print(overall.round(3))

    # 2. MAE by forecast horizon (h01 = 5 min ... h12 = 60 min) -----
    by_horizon = pd.DataFrame({f"h{h + 1:02d}": [mae(Y[:, h][mask[:, h]], P[:, h][mask[:, h]]) for P in preds.values()]
                               for h in range(H)}, index=list(preds))
    for name, m in mae_only.items():
        by_horizon.loc[name] = m.drop("overall").values
    by_horizon.to_csv(OUT + "mae_by_horizon.csv", float_format="%.4f")
    line_plot(by_horizon, 5 * np.arange(1, H + 1), "Minutes ahead", "Validation MAE by forecast horizon",
              "mae_by_horizon.png")

    # 3. MAE by hour of day -----
    by_hour = pd.DataFrame({h: [mae(Y[mask & (hour == h)], P[mask & (hour == h)]) for P in preds.values()]
                            for h in range(24)}, index=list(preds))
    by_hour.to_csv(OUT + "mae_by_hour.csv", float_format="%.4f")
    line_plot(by_hour, range(24), "Hour of day", "Validation MAE by time of day", "mae_by_hour.png")

    # 4. MAE by traffic state (true speed) and day type -----
    groups = {
        "Jammed (<30 mph)": mask & (Y < 30),
        "Slowing (30-50 mph)": mask & (Y >= 30) & (Y < 50),
        "Free-flow (>=50 mph)": mask & (Y >= 50),
        "Weekday": mask & ~weekend,
        "Weekend": mask & weekend,
    }
    by_condition = pd.DataFrame({g: [mae(Y[m], P[m]) for P in preds.values()] for g, m in groups.items()},
                                index=list(preds))
    by_condition.loc["share of cells (%)"] = [100 * m.sum() / mask.sum() for m in groups.values()]
    by_condition.to_csv(OUT + "mae_by_condition.csv", float_format="%.4f")
    by_condition.drop("share of cells (%)").T.plot.bar(figsize=(9, 4.5), rot=0)
    plt.ylabel("MAE (mph)"); plt.title("Validation MAE by traffic state and day type")
    plt.grid(axis="y", alpha=0.3); plt.tight_layout()
    plt.savefig(OUT + "mae_by_condition.png", dpi=150); plt.close()

    # 5. MAE by sensor, and a map for the best model with predictions -----
    by_sensor = pd.DataFrame({name: [mae(Y[:, :, s][mask[:, :, s]], P[:, :, s][mask[:, :, s]]) for s in range(S)]
                              for name, P in preds.items()})
    by_sensor.index.name = "sensor_index"
    by_sensor.to_csv(OUT + "mae_by_sensor.csv", float_format="%.4f")

    best = overall.loc[list(preds), "MAE"].idxmin()
    meta = pd.read_csv("data/sensor_metadata.csv")
    plt.figure(figsize=(7, 6))
    sc = plt.scatter(meta["longitude"], meta["latitude"], c=by_sensor[best], cmap="viridis_r", s=30)
    plt.colorbar(sc, label="MAE (mph)")
    plt.xlabel("Longitude"); plt.ylabel("Latitude"); plt.title(f"Per-sensor validation MAE: {best}")
    plt.tight_layout(); plt.savefig(OUT + "mae_sensor_map.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
