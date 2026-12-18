"""Exp 6: CNN from scratch, plus transfer learning with pre-trained CNNs.
The pre-trained weights are downloaded by torchvision on first use (needs internet)."""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from common import digits, fit, n_params

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.synth import CLASSES, SHAPES, make_clip  # noqa: E402


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 2 * 2, 10))

    def forward(self, x):
        return self.net(x.view(-1, 1, 8, 8))


def shape_frames(n, seed):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        c, s, d = CLASSES[rng.integers(len(CLASSES))]
        X.append(make_clip(c, s, d, rng)[rng.integers(8)])
        y.append(SHAPES.index(s))
    x = torch.tensor(np.array(X), dtype=torch.float32).permute(0, 3, 1, 2) / 255
    mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(3, 1, 1)
    return (F.interpolate(x, 128, mode="bilinear") - mean) / std, torch.tensor(y)


def transfer(name):
    """Freeze a pre-trained backbone and train only a new linear classifier."""
    try:
        net = getattr(tvm, name)(weights="DEFAULT")
    except Exception as e:
        print(f"  {name}: could not download weights ({type(e).__name__}) - skipped")
        return
    if name.startswith("resnet"):
        net.fc = nn.Identity()
    else:
        net.classifier[-1] = nn.Identity()
    net.eval()
    with torch.no_grad():
        ftr, ytr = shape_frames(300, 0)
        fte, yte = shape_frames(150, 1)
        ftr = torch.cat([net(b) for b in ftr.split(32)])
        fte = torch.cat([net(b) for b in fte.split(32)])
    acc = fit(nn.Linear(ftr.shape[1], 3), ftr, fte, ytr, yte, epochs=40)
    print(f"  {name:20s} transfer accuracy (circle/square/triangle) {acc:.1%}")


def transfer_clip():
    """Same test with the frozen CLIP image encoder used by the search engine."""
    from engine.clip_model import get_clip
    rng = np.random.default_rng(0)

    def frames(n, seed):
        rng = np.random.default_rng(seed)
        X, y = [], []
        for _ in range(n):
            c, s, d = CLASSES[rng.integers(len(CLASSES))]
            X.append(make_clip(c, s, d, rng)[rng.integers(8)])
            y.append(SHAPES.index(s))
        return X, torch.tensor(y)

    clip = get_clip()
    xtr, ytr = frames(300, 0)
    xte, yte = frames(150, 1)
    ftr = torch.from_numpy(clip.encode_images(xtr))
    fte = torch.from_numpy(clip.encode_images(xte))
    acc = fit(nn.Linear(ftr.shape[1], 3), ftr, fte, ytr, yte, epochs=40, lr=0.02)
    print(f"  {'CLIP ViT-B/32':20s} transfer accuracy (circle/square/triangle) {acc:.1%}")


if __name__ == "__main__":
    torch.manual_seed(0)
    Xtr, Xte, ytr, yte = digits()
    m = SmallCNN()
    print(f"CNN from scratch: params {n_params(m)}  accuracy {fit(m, Xtr, Xte, ytr, yte):.1%}")
    print("Pre-trained models:")
    for name in ("resnet18", "mobilenet_v3_small", "vgg11"):
        transfer(name)
    transfer_clip()
