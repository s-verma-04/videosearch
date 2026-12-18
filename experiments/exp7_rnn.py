"""Exp 7: RNNs (vanilla, GRU, LSTM) detect the DIRECTION of motion in a video.
A model that averages the frames cannot know the order, so it fails."""
import numpy as np
import torch
import torch.nn as nn
from common import fit, n_params


def motion_data(n, seed):
    """A blob moves across 8 positions; each frame is a one-hot-like bump (8 values).
    Label: 0 = moves left to right, 1 = right to left."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, .1, (n, 8, 8)).astype(np.float32)
    for i in range(n):
        path = range(8) if y[i] == 0 else range(7, -1, -1)
        for t, p in enumerate(path):
            X[i, t, p] += 1
    return torch.from_numpy(X), torch.from_numpy(y)


class Recurrent(nn.Module):
    def __init__(self, cell):
        super().__init__()
        self.rnn = cell(8, 24, batch_first=True)
        self.out = nn.Linear(24, 2)

    def forward(self, x):
        return self.out(self.rnn(x)[0][:, -1])


class Average(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 24), nn.ReLU(), nn.Linear(24, 2))

    def forward(self, x):
        return self.net(x.mean(1))


if __name__ == "__main__":
    Xtr, ytr = motion_data(1000, 0)
    Xte, yte = motion_data(500, 1)
    for name, make in (("frame average", Average), ("vanilla RNN", lambda: Recurrent(nn.RNN)),
                       ("GRU", lambda: Recurrent(nn.GRU)), ("LSTM", lambda: Recurrent(nn.LSTM))):
        torch.manual_seed(0)
        m = make()
        print(f"{name:14s} params {n_params(m):5d}  accuracy {fit(m, Xtr, Xte, ytr, yte, epochs=15, lr=0.01):.1%}")
