"""Download model weights on first use (from the Ultralytics GitHub release assets).
Run  python -m engine.weights  to fetch everything ahead of time."""
import shutil
import sys
import threading
import urllib.request
from pathlib import Path

from .config import ASSETS, MODELS, WEIGHTS

_lock = threading.Lock()  # one download at a time (web sessions + indexing thread)


def weight_path(key):
    """Return a local path for a model, downloading it if needed."""
    name = WEIGHTS[key]
    p = Path(name)
    if p.is_absolute() or p.exists():
        return p
    target = MODELS / name
    if not target.exists():
        with _lock:
            if not target.exists():
                download(ASSETS + name, target)
    return target


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    print(f"Downloading {url}", file=sys.stderr, flush=True)
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    shutil.move(tmp, target)


def ready():
    """Which model files are already on disk (used by the web UI status bar)."""
    return {k: (MODELS / v).exists() or Path(v).exists() for k, v in WEIGHTS.items()}


if __name__ == "__main__":
    for key in WEIGHTS:
        print(key, weight_path(key))
