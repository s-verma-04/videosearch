"""Train the lab model with contrastive learning (CLIP-style).
Run:  python -m engine.train"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .models import DualEncoder, tokenize
from .synth import CLASSES, make_clip, to_tensor_array

CKPT = Path(__file__).resolve().parent.parent / "models" / "dual_encoder.pt"
TEMPLATES = ["{c} {s} moving {d}", "a {c} {s} moving {d}", "{c} {s} going {d}",
             "a {c} {s} moving to the {d}", "{c} {s} {d}"]


def batch(rng, n):
    idx = rng.integers(0, len(CLASSES), n)
    clips = [make_clip(*CLASSES[i], rng) for i in idx]
    caps = []
    for i in idx:
        c, s, d = CLASSES[i]
        caps.append(tokenize(rng.choice(TEMPLATES).format(c=c, s=s, d=d)))
    return torch.from_numpy(to_tensor_array(clips)), torch.tensor(caps), torch.tensor(idx)


@torch.no_grad()
def evaluate(model, n=360):
    """Fraction of unseen clips whose nearest caption is the right one (out of 72)."""
    model.eval()
    rng = np.random.default_rng(999)
    text = model.text(torch.tensor([tokenize(f"{c} {s} moving {d}") for c, s, d in CLASSES]))
    clips, _, idx = batch(rng, n)
    pred = (model.video(clips) @ text.T).argmax(1)
    model.train()
    return (pred == idx).float().mean().item()


def main(steps=600, bs=64):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = DualEncoder()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    start = time.time()
    for step in range(1, steps + 1):
        clips, caps, idx = batch(rng, bs)
        logits = model.video(clips) @ model.text(caps).T * model.scale.clamp(max=4).exp()
        same = (idx[:, None] == idx[None]).float()      # duplicates are also positives
        target = same / same.sum(1, keepdim=True)
        loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0 or step == steps:
            print(f"step {step}/{steps} loss {loss.item():.3f} top-1 {evaluate(model):.1%} "
                  f"({time.time() - start:.0f}s)", flush=True)
            CKPT.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), CKPT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    main(ap.parse_args().steps)
