"""Our own dual encoder: (CNN + RNN) for video, RNN for text.
Both map into the same 64-d space, so search = cosine similarity."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .synth import COLORS, SHAPES, DIRECTIONS

VOCAB = ["<pad>", "<unk>", "a", "the", "moving", "going", "to"] + list(COLORS) + SHAPES + list(DIRECTIONS)
W2I = {w: i for i, w in enumerate(VOCAB)}
EMB = 64


def tokenize(text, length=8):
    ids = [W2I.get(w, 1) for w in text.lower().replace(",", " ").split()][:length]
    return ids + [0] * (length - len(ids))


class FrameCNN(nn.Module):
    def __init__(self, out=128):
        super().__init__()
        layers, c = [], 5  # RGB + x,y coordinate channels (needed to sense position)
        for n in (24, 48, 64, 96):
            layers += [nn.Conv2d(c, n, 3, 2, 1), nn.BatchNorm2d(n), nn.ReLU()]
            c = n
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(96 * 4 * 4, out)

    def forward(self, x):
        n, _, h, w = x.shape
        ys = torch.linspace(-1, 1, h).view(1, 1, h, 1).expand(n, 1, h, w)
        xs = torch.linspace(-1, 1, w).view(1, 1, 1, w).expand(n, 1, h, w)
        # multiply by brightness so coordinates highlight where the object is
        m = x.amax(1, keepdim=True)
        x = torch.cat([x, xs * m, ys * m], 1)
        return F.relu(self.fc(self.conv(x).flatten(1)))


class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = FrameCNN()
        self.rnn = nn.GRU(128, 128, batch_first=True)
        self.proj = nn.Linear(128 * 2, EMB)

    def forward(self, clips):  # (B,T,3,H,W)
        b, t = clips.shape[:2]
        f = self.cnn(clips.flatten(0, 1)).view(b, t, -1)
        out, h = self.rnn(f)
        return F.normalize(self.proj(torch.cat([h[-1], f.mean(1)], 1)), dim=1)


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), 64, padding_idx=0)
        self.rnn = nn.GRU(64, 128, batch_first=True)
        self.proj = nn.Linear(128, EMB)

    def forward(self, ids):
        out, _ = self.rnn(self.emb(ids))
        last = (ids != 0).sum(1).clamp(min=1) - 1
        return F.normalize(self.proj(out[torch.arange(len(ids)), last]), dim=1)


class DualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.video = VideoEncoder()
        self.text = TextEncoder()
        self.scale = nn.Parameter(torch.tensor(2.3))  # log temperature
