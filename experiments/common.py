"""Shared data and training loop (digits dataset ships with scikit-learn)."""
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def digits():
    d = load_digits()
    X = torch.tensor(d.data / 16.0, dtype=torch.float32)
    y = torch.tensor(d.target)
    return train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)


def fit(model, Xtr, Xte, ytr, yte, epochs=30, lr=0.005):
    opt = torch.optim.Adam(model.parameters(), lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for i in torch.randperm(len(Xtr)).split(64):
            opt.zero_grad()
            loss_fn(model(Xtr[i]), ytr[i]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return (model(Xte).argmax(1) == yte).float().mean().item()


def n_params(m):
    return sum(p.numel() for p in m.parameters())
