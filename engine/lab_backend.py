"""The lab model: our own CNN + GRU dual encoder, trained from scratch on synthetic clips
(coloured shapes moving in one of four directions). It is kept as a second search mode to show
the neural-network coursework working inside the product."""
import threading

import cv2
import numpy as np
import torch

from .models import VOCAB, DualEncoder, tokenize
from .synth import FRAMES, SIZE, to_tensor_array
from .train import CKPT


class LabModel:
    min_score = 0.45

    def __init__(self):
        if not CKPT.exists():
            raise RuntimeError("No trained lab model. Run: python -m engine.train")
        self.model = DualEncoder()
        self.model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
        self.model.eval()

    @staticmethod
    def small(frame_rgb):
        return cv2.resize(frame_rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)

    @torch.no_grad()
    def encode_window(self, small_frames):
        """Frames already resized to 64x64 -> 64-d vector (uses FRAMES evenly spaced frames)."""
        idx = np.linspace(0, len(small_frames) - 1, FRAMES).round().astype(int)
        clip = np.stack([small_frames[i] for i in idx])
        return self.model.video(torch.from_numpy(to_tensor_array(clip[None])))[0].numpy()

    @torch.no_grad()
    def encode_text(self, query):
        return self.model.text(torch.tensor([tokenize(query)]))[0].numpy()

    @staticmethod
    def unknown_words(query):
        return [w for w in query.lower().replace(",", " ").split() if w not in VOCAB]


_instance = None
_init_lock = threading.Lock()


def get_lab():
    global _instance
    if _instance is None:
        with _init_lock:
            if _instance is None:
                _instance = LabModel()
    return _instance


def lab_available():
    return CKPT.exists()
