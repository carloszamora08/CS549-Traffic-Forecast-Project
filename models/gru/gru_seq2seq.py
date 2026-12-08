"""GRU seq2seq on the preprocessed traffic data."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn

GRU_DIR = Path(__file__).resolve().parent
ROOT_DIR = GRU_DIR.parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "preprocessed"
RESULTS_DIR = GRU_DIR / "gru_training_results"
NUM_SENSORS = 207
HORIZON = 12

sys.path.insert(0, str(ROOT_DIR))
from starter_code.load_data import load_split as load_raw_split
from preprocessing.starter_preprocessing import fit_scaler


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(split):
    """Returns X (scaled), Y_scaled or None, Y_mph or None, valid [S,207] bool."""
    path = PROCESSED_DIR / f"{split}_processed.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run preprocessing first.")
    d = np.load(path, allow_pickle=False)
    X = d["X"].astype(np.float32)
    Y_scaled = d["Y_scaled"].astype(np.float32) if "Y_scaled" in d.files else None
    Y_mph = d["Y_mph"].astype(np.float32) if "Y_mph" in d.files else None
    valid = d["valid_mask"].astype(bool)
    return X, Y_scaled, Y_mph, valid


def get_scaler():
    train = load_raw_split("train")
    return fit_scaler(train["X"], train["valid_mask"])


class GRUSeq2Seq(nn.Module):
    def __init__(self, num_sensors=NUM_SENSORS, hidden_size=256, num_layers=2,
                 dropout=0.2, horizon=HORIZON, input_clip=10.0):
        super().__init__()
        self.input_clip = input_clip
        self.horizon = horizon
        # learned weight on the last observed value, one per forecast step (starts at 1)
        self.skip = nn.Parameter(torch.ones(horizon))
        self.encoder = nn.GRU(num_sensors, hidden_size, num_layers,
                              batch_first=True, dropout=dropout)
        self.decoder = nn.GRU(num_sensors, hidden_size, num_layers,
                              batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, num_sensors))

    def forward(self, x_n, y_n=None, valid=None, tf_ratio=0.0):
        """x_n: normalized inputs [B,12,N]. Returns normalized predictions [B,H,N].
        Each prediction = skip[h] * last observed value + learned correction (scaled units)."""
        c = self.input_clip
        _, h = self.encoder(x_n.clamp(-c, c))
        last = x_n[:, -1, :]
        dec_in = last.clamp(-c, c)
        outs = []
        for t in range(self.horizon):
            o, h = self.decoder(dec_in.unsqueeze(1), h)
            pred = self.skip[t] * last + self.head(o[:, 0, :])
            outs.append(pred)
            pred_in = pred.clamp(-c, c)
            if self.training and y_n is not None and torch.rand(1).item() < tf_ratio:
                # teacher forcing, but never feed fake values at invalid sensors
                dec_in = torch.where(valid, y_n[:, t, :].clamp(-c, c), pred_in.detach())
            else:
                dec_in = pred_in
        return torch.stack(outs, dim=1)