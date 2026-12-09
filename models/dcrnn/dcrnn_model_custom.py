from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors

HISTORY = 12
HORIZON = 12
NUM_SENSORS = 207


def build_graph(metadata_path, k=5):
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
    row_sum = adjacency.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    forward = adjacency / row_sum
    backward = adjacency.T / np.maximum(adjacency.T.sum(axis=1, keepdims=True), 1e-8)
    return forward.astype(np.float32), backward.astype(np.float32)


class DiffusionGraphConv(nn.Module):
    def __init__(self, input_dim, output_dim, supports, order=2):
        super().__init__()
        self.order = order
        for i, support in enumerate(supports):
            self.register_buffer(f"support_{i}", torch.tensor(support, dtype=torch.float32))
        self.num_supports = len(supports)
        self.projection = nn.Linear(input_dim * (1 + self.num_supports * order), output_dim)

    def forward(self, x):
        features = [x]
        for i in range(self.num_supports):
            support = getattr(self, f"support_{i}")
            propagated = x
            for _ in range(self.order):
                propagated = torch.einsum("nm,bmc->bnc", support, propagated)
                features.append(propagated)
        return self.projection(torch.cat(features, dim=-1))


class DCRNNCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, supports, order=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.gates = DiffusionGraphConv(input_dim + hidden_dim, 2 * hidden_dim, supports, order)
        self.candidate = DiffusionGraphConv(input_dim + hidden_dim, hidden_dim, supports, order)

    def forward(self, x, h):
        combined = torch.cat([x, h], dim=-1)
        update, reset = torch.sigmoid(self.gates(combined)).chunk(2, dim=-1)
        candidate_input = torch.cat([x, reset * h], dim=-1)
        candidate = torch.tanh(self.candidate(candidate_input))
        return (1.0 - update) * h + update * candidate


class DCRNN(nn.Module):
    def __init__(self, supports, hidden_dim=64, horizon=HORIZON, dropout=0.10):
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.encoder = DCRNNCell(1, hidden_dim, supports)
        self.decoder = DCRNNCell(1, hidden_dim, supports)
        self.output = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        self.skip = nn.Parameter(torch.ones(horizon))

    def forward(self, x, target=None, valid=None, teacher_forcing=0.0):
        batch, _, sensors = x.shape
        h = torch.zeros(batch, sensors, self.hidden_dim, device=x.device)
        for t in range(x.shape[1]):
            h = self.encoder(x[:, t, :].unsqueeze(-1), h)
        last = x[:, -1, :].unsqueeze(-1)
        decoder_input = last
        predictions = []
        for t in range(self.horizon):
            h = self.decoder(decoder_input, h)
            prediction = self.skip[t] * last + self.output(h).squeeze(-1).unsqueeze(-1)
            predictions.append(prediction.squeeze(-1))
            next_input = prediction
            if self.training and target is not None and valid is not None and np.random.random() < teacher_forcing:
                next_input = torch.where(valid.unsqueeze(-1), target[:, t, :].unsqueeze(-1), next_input)
            decoder_input = next_input.detach() if self.training else next_input
        return torch.stack(predictions, dim=1)
