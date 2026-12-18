"""Exp 3 & 4: Single-layer and multi-layer perceptrons, binary and multiclass."""
import torch
import torch.nn as nn
from common import digits, fit

torch.manual_seed(0)
Xtr, Xte, ytr, yte = digits()


def slp(k):
    return nn.Linear(64, k)


def mlp(k):
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, k))


print("Binary problem (is the digit even or odd?)")
for name, m in (("single-layer", slp(2)), ("multi-layer", mlp(2))):
    print(f"  {name:13s} test accuracy {fit(m, Xtr, Xte, ytr % 2, yte % 2):.1%}")
print("Multiclass problem (digits 0-9)")
for name, m in (("single-layer", slp(10)), ("multi-layer", mlp(10))):
    print(f"  {name:13s} test accuracy {fit(m, Xtr, Xte, ytr, yte):.1%}")
