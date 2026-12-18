"""Indexing pipeline. One pass over the video:

  frames --> cut detector --> segments (one per shot, long shots split into <= 5 s moments)
                         \\--> 2-second windows for the lab model
  each segment --> 3 keyframes --> Analyzer (CLIP + YOLO detector + species classifier)

Afterwards consecutive shots that look alike are grouped into scenes, and everything is saved
to the library."""
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from . import library
from .media import make_playable, parse_subtitles
from .shots import CutDetector


def _noop(fraction, message=""):
    pass


def index_video(src, name=None, subtitles=None, progress=_noop, analyzer=None, lab=False):
    """Add a video file to the library and return its id. lab=True also stores lab-model
    embeddings (only meaningful for the synthetic coloured-shape videos it was trained on)."""
    src = Path(src)
    name = name or src.name
    clock = time.time()
    digest = library.digest(src)
    for meta in library.all_videos():
        if meta.get("digest") == digest:
            progress(1.0, "Already in the library")
            return meta["id"]

    vid = library.make_id(name)
    C.VIDEOS.mkdir(parents=True, exist_ok=True)
    playable = make_playable(src, C.VIDEOS / f"{vid}{src.suffix.lower()}", progress)
    try:
        progress(0.0, "Loading AI models")
        result = _scan(playable, vid, analyzer or _get_analyzer(), progress, lab)
    except BaseException:
        playable.unlink(missing_ok=True)
        shutil.rmtree(library.folder(vid), ignore_errors=True)
        raise
    cues = parse_subtitles(subtitles) if subtitles else []
    meta = {"id": vid, "name": name, "file": playable.name, "digest": digest,
            "added": datetime.now().isoformat(timespec="seconds")}
    _save(vid, meta, result, cues, clock)
    progress(1.0, "Done")
    return vid


def reindex(vid, progress=_noop, analyzer=None):
    """Run the analysis again on a video that is already in the library (e.g. after a model update)."""
    old = library.load(vid)
    clock = time.time()
    progress(0.0, "Loading AI models")
    result = _scan(C.VIDEOS / old["file"], vid, analyzer or _get_analyzer(), progress, old.get("lab") is not None)
    meta = {k: old[k] for k in ("id", "name", "file", "digest", "added")}
    _save(vid, meta, result, old.get("subtitles") or [], clock)
    progress(1.0, "Done")
    return vid


def _save(vid, meta, result, cues, clock):
    meta.update({
        "index_seconds": round(time.time() - clock, 1), "has_subtitles": bool(cues), **result["info"],
        "shots": result["shots"], "scenes": result["scenes"], "segments": result["segments"],
        "summary": summarize(result["segments"]),
    })
    library.save(vid, meta, result["vectors"], result["lab"], cues)


_analyzer = None
_analyzer_lock = threading.Lock()


def _get_analyzer():
    global _analyzer
    if _analyzer is None:
        with _analyzer_lock:
            if _analyzer is None:
                from .analyzer import Analyzer
                _analyzer = Analyzer()
    return _analyzer


get_analyzer = _get_analyzer


def _scan(path, vid, analyzer, progress, use_lab=False):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Cannot open the video (unsupported or damaged file)")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and 1 <= fps <= 240 else 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(fps / C.CUT_SAMPLE_FPS))
    detector = CutDetector(fps / step)
    thumbs = library.folder(vid) / "thumbs"
    thumbs.mkdir(parents=True, exist_ok=True)
    for old in thumbs.glob("*.jpg"):
        old.unlink()

    lab = None
    if use_lab:
        from .lab_backend import get_lab
        lab = get_lab()

    segments, vectors = [], []
    lab_times, lab_vecs, lab_buf = [], [], []
    buf, seg_start, shot = [], 0.0, 0

    def close(end, frames):
        if not frames:
            return
        k = min(C.KEYFRAMES_PER_SEGMENT, len(frames))
        picks = [frames[int((i + 0.5) * len(frames) / k)][1] for i in range(k)]
        vec, info = analyzer.analyze(picks)
        n = len(segments)
        thumb = picks[info.pop("thumb_index")]
        h, w = thumb.shape[:2]
        tw = 320
        cv2.imwrite(str(thumbs / f"{n:04d}.jpg"),
                    cv2.cvtColor(cv2.resize(thumb, (tw, max(1, round(h * tw / w))), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
        segments.append({"i": n, "start": round(seg_start, 3), "end": round(end, 3), "shot": shot,
                         "thumb": f"{n:04d}.jpg", **info})
        vectors.append(vec)

    def flush_lab(end):
        if lab is not None and len(lab_buf) >= 2:
            lab_times.append([lab_buf[0][0], end])
            lab_vecs.append(lab.encode_window([f for _, f in lab_buf]))

    i = -1
    last_report = 0.0
    while True:
        i += 1
        if i % step:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        scale = 640 / max(rgb.shape[:2])
        if scale < 1:
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        # lab model: fixed 2-second windows
        if lab is not None:
            if lab_buf and t >= len(lab_times) * C.LAB_SEGMENT_SECONDS + C.LAB_SEGMENT_SECONDS - 1e-6:
                flush_lab(t)
                lab_buf = []
            lab_buf.append((t, lab.small(rgb)))

        cut = detector.update(rgb, t)
        if cut is not None:
            if cut - seg_start >= 0.3:
                close(cut, [x for x in buf if x[0] < cut])
                buf, seg_start = [x for x in buf if x[0] >= cut], cut
            shot += 1
        elif t - seg_start >= C.MAX_SEGMENT_SECONDS and detector.run is None:
            close(t, buf)
            buf, seg_start = [], t
        buf.append((t, rgb))

        if total and time.time() - last_report > 0.5:
            last_report = time.time()
            progress(min(0.99, i / total), f"Analysing {t:.0f}s of {total / fps:.0f}s")
    cap.release()

    duration = max(i / fps, (total / fps) if total else 0)
    cut = detector.finish()
    if cut is not None and cut - seg_start >= 0.3 and duration - cut >= 0.3:
        close(cut, [x for x in buf if x[0] < cut])
        buf, seg_start, shot = [x for x in buf if x[0] >= cut], cut, shot + 1
    if not segments and not buf:
        raise ValueError("The video has no readable frames")
    if segments and buf and duration - seg_start < 0.5:
        segments[-1]["end"] = round(duration, 3)  # a tiny tail joins the previous segment
    else:
        close(duration, buf)
    if lab is not None:
        flush_lab(duration)

    vectors = np.array(vectors, np.float32)
    shots = _shots(segments)
    scenes = _scenes(segments, vectors)
    return {
        "info": {"duration": round(duration, 3), "fps": round(fps, 3), "width": width, "height": height,
                 "frames": total or i},
        "segments": segments, "vectors": vectors, "shots": shots, "scenes": scenes,
        "lab": {"times": np.array(lab_times, np.float32), "vectors": np.array(lab_vecs, np.float32)}
        if lab_vecs else None,
    }


def _shots(segments):
    shots = {}
    for s in segments:
        a = shots.setdefault(s["shot"], [s["start"], s["end"]])
        a[1] = s["end"]
    return [shots[k] for k in sorted(shots)]


def _scenes(segments, vectors, threshold=0.80):
    """Group consecutive shots whose average CLIP embeddings are similar into one scene."""
    if not segments:
        return []
    shot_ids = sorted({s["shot"] for s in segments})
    shot_vec = {}
    for sid in shot_ids:
        v = vectors[[s["i"] for s in segments if s["shot"] == sid]].mean(0)
        shot_vec[sid] = v / np.linalg.norm(v)
    scene_of, scene = {}, 0
    for a, b in zip(shot_ids, shot_ids[1:]):
        scene_of.setdefault(a, scene)
        if float(shot_vec[a] @ shot_vec[b]) < threshold:
            scene += 1
        scene_of[b] = scene
    scene_of.setdefault(shot_ids[0], 0)
    out = []
    for s in segments:
        s["scene"] = scene_of[s["shot"]]
        if not out or out[-1]["scene"] != s["scene"]:
            out.append({"scene": s["scene"], "start": s["start"], "end": s["end"], "labels": {}})
        out[-1]["end"] = s["end"]
        for t in s["tags"]:
            if t["kind"] in ("scene", "animal"):
                out[-1]["labels"][t["name"]] = out[-1]["labels"].get(t["name"], 0) + 1
    for sc in out:
        sc["label"] = ", ".join(sorted(sc["labels"], key=lambda k: -sc["labels"][k])[:2]) or "scene"
        del sc["labels"]
    return out


def summarize(segments):
    """What appears in the video and when: {kind: {name: {segments, max_count, species, times}}}."""
    out = {}
    for s in segments:
        for t in s["tags"]:
            if t["kind"] == "color":
                continue
            e = out.setdefault(t["kind"], {}).setdefault(
                t["name"], {"segments": 0, "max_count": 0, "species": [], "times": [], "conf": 0.0})
            e["segments"] += 1
            e["conf"] = max(e["conf"], t["conf"])
            e["max_count"] = max(e["max_count"], t.get("count") or 0)
            if t.get("species") and t["species"] not in e["species"] and t["species"].lower() != t["name"]:
                e["species"].append(t["species"])
            if e["times"] and abs(e["times"][-1][1] - s["start"]) < 0.05:
                e["times"][-1][1] = s["end"]  # merge touching ranges
            else:
                e["times"].append([s["start"], s["end"]])
    return out
