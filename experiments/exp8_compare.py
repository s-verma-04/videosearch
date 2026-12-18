"""Outcome 5: compare DNN, CNN and RNN on the same task (digits)."""
import time
import torch
import torch.nn as nn
from common import digits, fit, n_params
from exp6_cnn import SmallCNN


class RowRNN(nn.Module):
    """Reads the 8x8 image as a sequence of 8 rows."""
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(8, 48, batch_first=True)
        self.out = nn.Linear(48, 10)

    def forward(self, x):
        return self.out(self.rnn(x.view(-1, 8, 8))[0][:, -1])


Xtr, Xte, ytr, yte = digits()
print(f"{'model':6s}{'params':>8s}{'accuracy':>10s}{'seconds':>9s}")
for name, make in (("DNN", lambda: nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 64),
                                                 nn.ReLU(), nn.Linear(64, 10))),
                   ("CNN", SmallCNN), ("RNN", RowRNN)):
    torch.manual_seed(0)
    m = make()
    t = time.time()
    acc = fit(m, Xtr, Xte, ytr, yte)
    print(f"{name:6s}{n_params(m):8d}{acc:10.1%}{time.time() - t:9.1f}")
