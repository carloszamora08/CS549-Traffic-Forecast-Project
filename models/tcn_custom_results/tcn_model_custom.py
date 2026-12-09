from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors

HISTORY = 12
HORIZON = 12
NUM_SENSORS = 207


def build_graph(metadata_path, k=8):
    metadata = pd.read_csv(metadata_path)
    coords = np.radians(metadata[["latitude", "longitude"]].to_numpy())
    knn = NearestNeighbors(n_neighbors=k + 1, metric="haversine")
    knn.fit(coords)
    distances, neighbors = knn.kneighbors(coords)
    distances, neighbors = distances[:, 1:], neighbors[:, 1:]
    sigma = max(float(np.std(distances)), 1e-6)
    adjacency = np.zeros((len(coords), len(coords)), dtype=np.float32)
    for i in range(len(coords)):
        for q, j in enumerate(neighbors[i]):
            weight = float(np.exp(-((distances[i, q] / sigma) ** 2)))
            adjacency[i, j] = max(adjacency[i, j], weight)
            adjacency[j, i] = max(adjacency[j, i], weight)
    adjacency += np.eye(len(coords), dtype=np.float32)
    adjacency /= np.maximum(adjacency.sum(axis=1, keepdims=True), 1e-8)
    return adjacency.astype(np.float32)


class GraphTemporalConvNet(nn.Module):
    def __init__(self, adjacency, hidden=96, horizon=HORIZON, dropout=0.10):
        super().__init__()
        self.horizon = horizon
        self.register_buffer("adjacency", torch.tensor(adjacency, dtype=torch.float32))
        self.temporal = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=3, padding=2, dilation=2),
            nn.GELU(),
            nn.BatchNorm1d(hidden),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=4, dilation=4),
            nn.GELU(),
            nn.BatchNorm1d(hidden),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + 4 + 5, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.direct = nn.Linear(HISTORY, horizon)
        self.skip_weight = nn.Parameter(torch.tensor(0.35))

    def forward(self, x, future_time):
        # x: [B, history, sensors], future_time: [B, horizon, 5]
        graph_x = 0.65 * x + 0.35 * torch.einsum("nm,btm->btn", self.adjacency, x)
        b, t, n = graph_x.shape
        z = graph_x.permute(0, 2, 1).reshape(b * n, 1, t)
        z = self.temporal(z)[:, :, -1].reshape(b, n, -1)
        last = x[:, -1, :]
        mean3 = x[:, -3:, :].mean(dim=1)
        mean6 = x[:, -6:, :].mean(dim=1)
        trend = x[:, -1, :] - x[:, -4, :]
        static = torch.stack([last, mean3, mean6, trend], dim=-1)
        context = z.unsqueeze(1).expand(-1, self.horizon, -1, -1)
        static = static.unsqueeze(1).expand(-1, self.horizon, -1, -1)
        calendar = future_time.unsqueeze(2).expand(-1, -1, n, -1)
        delta = self.head(torch.cat([context, static, calendar], dim=-1)).squeeze(-1)
        direct = self.direct(x.permute(0, 2, 1)).permute(0, 2, 1)
        return last.unsqueeze(1) + self.skip_weight * delta + 0.25 * direct
