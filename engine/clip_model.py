"""CLIP (ViT-B/32) image and text encoders, used for free-text search, search by
example image and zero-shot scene recognition."""
import threading
import warnings
from functools import lru_cache

import cv2
import numpy as np
import torch

from .clip_tokenizer import Tokenizer
from .weights import weight_path

_lock = threading.Lock()


def _jit_load(path, device):
    try:  # newer PyTorch versions keep the TorchScript loader only here
        from torch.jit._serialization import load
    except ImportError:
        load = torch.jit.load
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load(str(path), map_location=device)


class Clip:
    size = 224

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _jit_load(weight_path("clip"), self.device).eval()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model.to(self.dtype)
        self.tokenizer = Tokenizer()

    def _prep(self, frames_rgb):
        """uint8 RGB frames -> float tensor (N,3,224,224) in [0,1] (normalisation is inside the model)."""
        x = np.stack([cv2.resize(f, (self.size, self.size), interpolation=cv2.INTER_AREA) for f in frames_rgb])
        return torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device, self.dtype) / 255.0

    @torch.inference_mode()
    def encode_images(self, frames_rgb, batch=32):
        out = []
        for i in range(0, len(frames_rgb), batch):
            with _lock:
                f = self.model.encode_image(self._prep(frames_rgb[i:i + batch]))
            out.append(f.float().cpu())
        f = torch.cat(out)
        return torch.nn.functional.normalize(f, dim=1).numpy()

    @torch.inference_mode()
    def encode_texts(self, texts):
        tokens = torch.from_numpy(self.tokenizer(texts)).to(self.device)
        with _lock:
            f = self.model(tokens)
        return torch.nn.functional.normalize(f.float().cpu(), dim=1).numpy()

    def encode_prompts(self, phrases, templates):
        """Prompt ensembling: average the embeddings of each phrase over several templates."""
        flat = [t.format(p) for p in phrases for t in templates]
        e = self.encode_texts(flat).reshape(len(phrases), len(templates), -1).mean(1)
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    @lru_cache(maxsize=512)
    def encode_query(self, query):
        q = query.strip()
        e = self.encode_texts([q, f"a photo of {q}.", f"a video frame showing {q}."]).mean(0)
        return e / np.linalg.norm(e)


_instance = None
_init_lock = threading.Lock()


def get_clip():
    global _instance
    if _instance is None:
        with _init_lock:
            if _instance is None:
                _instance = Clip()
    return _instance
