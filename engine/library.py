"""On-disk video library.

data/videos/<id>.mp4              playable copy of the video
data/library/<id>/meta.json       video info, shots, scenes, segments with tags and boxes
data/library/<id>/vectors.npy     CLIP embedding of every segment (float16)
data/library/<id>/lab.npz         lab-model embeddings of fixed 2-second windows
data/library/<id>/subtitles.json  subtitle cues, if any
data/library/<id>/thumbs/*.jpg    one thumbnail per segment"""
import hashlib
import json
import re
import shutil
import threading
from pathlib import Path

import numpy as np

from .config import LIBRARY, VIDEOS

_cache = {}
_lock = threading.Lock()


def make_id(filename):
    stem = re.sub(r"[^a-z0-9]+", "-", Path(filename).stem.lower()).strip("-")[:40] or "video"
    base, n = stem, 2
    while (LIBRARY / stem).exists():
        stem = f"{base}-{n}"
        n += 1
    return stem


def folder(vid):
    if not re.fullmatch(r"[a-z0-9-]+", vid or ""):
        raise KeyError(vid)
    return LIBRARY / vid


def ids():
    if not LIBRARY.exists():
        return []
    return sorted(p.name for p in LIBRARY.iterdir() if (p / "meta.json").exists())


def load(vid):
    """meta dict plus 'vectors' (N,512), 'lab' and 'subtitles', cached until the files change."""
    f = folder(vid) / "meta.json"
    if not f.exists():
        raise KeyError(vid)
    stamp = f.stat().st_mtime_ns
    with _lock:
        hit = _cache.get(vid)
        if hit and hit[0] == stamp:
            return hit[1]
    meta = json.loads(f.read_text())
    d = folder(vid)
    meta["vectors"] = np.load(d / "vectors.npy").astype(np.float32) if (d / "vectors.npy").exists() else None
    lab = d / "lab.npz"
    meta["lab"] = dict(np.load(lab)) if lab.exists() else None
    subs = d / "subtitles.json"
    meta["subtitles"] = json.loads(subs.read_text()) if subs.exists() else []
    with _lock:
        _cache[vid] = (stamp, meta)
    return meta


def all_videos():
    out = []
    for vid in ids():
        try:
            out.append(load(vid))
        except Exception:  # a half-written or damaged entry should not break the library
            continue
    return out


def save(vid, meta, vectors, lab=None, subtitles=None):
    d = folder(vid)
    (d / "thumbs").mkdir(parents=True, exist_ok=True)
    np.save(d / "vectors.npy", np.asarray(vectors, np.float16))
    if lab is not None:
        np.savez(d / "lab.npz", **lab)
    if subtitles is not None:
        (d / "subtitles.json").write_text(json.dumps(subtitles))
    tmp = d / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1))
    tmp.replace(d / "meta.json")  # written last, so a video appears only when complete


def save_subtitles(vid, cues):
    d = folder(vid)
    (d / "subtitles.json").write_text(json.dumps(cues))
    (d / "meta.json").touch()  # invalidate cache
    meta = json.loads((d / "meta.json").read_text())
    meta["has_subtitles"] = bool(cues)
    (d / "meta.json").write_text(json.dumps(meta, indent=1))


def delete(vid):
    d = folder(vid)
    meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
    shutil.rmtree(d, ignore_errors=True)
    if meta.get("file"):
        (VIDEOS / meta["file"]).unlink(missing_ok=True)
    with _lock:
        _cache.pop(vid, None)


def digest(path, limit=8 << 20):
    """Short hash of the first 8 MB, used to spot a video that is already in the library."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        h.update(f.read(limit))
    return h.hexdigest()[:16]
