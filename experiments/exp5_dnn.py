"""Exp 5: Deep neural network - effect of depth, batch-norm and dropout."""
import torch
import torch.nn as nn
from common import digits, fit, n_params

Xtr, Xte, ytr, yte = digits()


def dnn(depth, regularise):
    layers, c = [], 64
    for _ in range(depth):
        layers.append(nn.Linear(c, 64))
        if regularise:
            layers.append(nn.BatchNorm1d(64))
        layers.append(nn.ReLU())
        if regularise:
            layers.append(nn.Dropout(0.2))
        c = 64
    return nn.Sequential(*layers, nn.Linear(c, 10))


for depth in (1, 3, 6):
    for reg in (False, True):
        torch.manual_seed(0)
        m = dnn(depth, reg)
        acc = fit(m, Xtr, Xte, ytr, yte)
        print(f"hidden layers {depth}  batchnorm+dropout {str(reg):5s}  params {n_params(m):6d}  accuracy {acc:.1%}")
