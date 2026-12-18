"""Synthetic video clips (moving coloured shapes) with exact labels.
Used to train our own models without downloading any dataset."""
import cv2
import numpy as np

COLORS = {"red": (230, 40, 40), "green": (40, 200, 70), "blue": (50, 90, 235),
          "yellow": (240, 220, 40), "purple": (170, 60, 200), "white": (240, 240, 240)}
SHAPES = ["circle", "square", "triangle"]
DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}
CLASSES = [(c, s, d) for c in COLORS for s in SHAPES for d in DIRECTIONS]
SIZE, FRAMES = 64, 8


def draw_frame(color, shape, cx, cy, r, bg):
    img = np.full((SIZE, SIZE, 3), bg, np.uint8)
    cx, cy, r, col = int(cx), int(cy), int(r), COLORS[color]
    if shape == "circle":
        cv2.circle(img, (cx, cy), r, col, -1)
    elif shape == "square":
        cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), col, -1)
    else:
        pts = np.array([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], np.int32)
        cv2.fillPoly(img, [pts], col)
    return img


def make_clip(color, shape, direction, rng, frames=FRAMES):
    """Return (frames, 64, 64, 3) uint8 RGB."""
    dx, dy = DIRECTIONS[direction]
    r = rng.integers(7, 13)
    travel = rng.uniform(22, 36)
    cx = SIZE / 2 - dx * travel / 2 + rng.uniform(-10, 10) * (dx == 0)
    cy = SIZE / 2 - dy * travel / 2 + rng.uniform(-10, 10) * (dy == 0)
    bg = int(rng.integers(0, 50))
    clip = [draw_frame(color, shape, cx + dx * travel * t / (frames - 1),
                       cy + dy * travel * t / (frames - 1), r, bg) for t in range(frames)]
    return np.stack(clip)


def to_tensor_array(clips):
    """(N,T,H,W,3) uint8 -> (N,T,3,H,W) float32 in [0,1]."""
    return np.asarray(clips, np.float32).transpose(0, 1, 4, 2, 3) / 255.0
