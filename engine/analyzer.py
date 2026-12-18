"""Per-segment visual analysis:
  * CLIP embedding of the keyframes (for free-text and image search)
  * CLIP zero-shot scene, indoor/outdoor and day/night tags
  * YOLO11 detection of people, animals and objects (COCO, 80 classes) with counts and boxes
  * YOLO11 ImageNet classifier on each animal crop to name the species
    (it can also report an animal that the detector does not know, such as a monkey or butterfly)
  * dominant colours"""
import threading

import cv2
import numpy as np

from . import config as C
from .clip_model import get_clip
from .vocab import (COCO_ANIMALS, COMPATIBLE, LIGHT, NEGATIVES, SCENES, SETTING, TEMPLATES,
                    imagenet_group)
from .weights import weight_path

_lock = threading.Lock()

COLOR_NAMES = {  # name -> RGB reference
    "red": (200, 40, 40), "orange": (235, 130, 40), "yellow": (230, 210, 60),
    "green": (60, 150, 60), "blue": (50, 90, 200), "purple": (130, 60, 160),
    "pink": (230, 140, 180), "brown": (120, 80, 50), "white": (235, 235, 235),
    "gray": (128, 128, 128), "black": (20, 20, 20),
}


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def pretty(name):
    return name.replace("_", " ")


class Analyzer:
    def __init__(self):
        from ultralytics import YOLO
        self.clip = get_clip()
        self.detector = YOLO(str(weight_path("detector")), task="detect")
        self.classifier = YOLO(str(weight_path("classifier")), task="classify")
        self.scene_names = list(SCENES)
        self.scene_emb = self.clip.encode_prompts(list(SCENES.values()), TEMPLATES)
        self.setting_emb = self.clip.encode_prompts(list(SETTING.values()), TEMPLATES)
        self.light_emb = self.clip.encode_prompts(list(LIGHT.values()), TEMPLATES)
        self.negative_emb = self.clip.encode_prompts(NEGATIVES, TEMPLATES)

    # ------------------------------------------------------------------ public
    def analyze(self, keyframes):
        """keyframes: list of uint8 RGB frames from one segment -> (vector, info dict)."""
        with _lock:
            emb = self.clip.encode_images(keyframes)
            vec = emb.mean(0)
            vec /= np.linalg.norm(vec)
            tags = self._scene_tags(vec)
            det_tags, boxes, best = self._detect(keyframes)
            tags += det_tags
            tags += self._colors(keyframes[len(keyframes) // 2])
        info = {"tags": tags, "boxes": boxes, "thumb_index": best, "caption": caption(tags)}
        return vec.astype(np.float32), info

    # ------------------------------------------------------------------ scenes
    def _scene_tags(self, vec):
        tags = []
        p = softmax(100 * self.scene_emb @ vec)
        for i in np.argsort(-p)[:2]:
            if p[i] >= C.SCENE_CONF:
                tags.append({"name": self.scene_names[i], "kind": "scene", "conf": round(float(p[i]), 3)})
        ps = softmax(100 * self.setting_emb @ vec)
        setting = list(SETTING)[int(ps.argmax())]
        if ps.max() < 0.65:
            return tags
        tags.append({"name": setting, "kind": "setting", "conf": round(float(ps.max()), 3)})
        if setting == "outdoors":
            pl = softmax(100 * self.light_emb @ vec)
            if pl.max() >= 0.7:
                tags.append({"name": list(LIGHT)[int(pl.argmax())], "kind": "setting",
                             "conf": round(float(pl.max()), 3)})
        return tags

    # ------------------------------------------------------------------ detection
    def _detect(self, frames):
        bgr = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in frames]
        results = self.detector.predict(bgr, conf=C.DET_CONF, verbose=False)
        per_class = {}  # name -> dict(count, conf, crop)
        frame_scores = []
        for fi, r in enumerate(results):
            names = [r.names[int(c)] for c in r.boxes.cls]
            confs = r.boxes.conf.cpu().numpy()
            xyxy = r.boxes.xyxy.cpu().numpy()
            frame_scores.append(float(confs.sum()))
            for name in set(names):
                idx = [i for i, n in enumerate(names) if n == name]
                entry = per_class.setdefault(name, {"count": 0, "conf": 0.0, "crop": None, "area": 0})
                entry["count"] = max(entry["count"], len(idx))
                entry["conf"] = max(entry["conf"], float(confs[idx].max()))
                for i in idx:  # keep the largest box of each class for species naming
                    x1, y1, x2, y2 = xyxy[i]
                    area = (x2 - x1) * (y2 - y1)
                    if area > entry["area"]:
                        entry["area"], entry["crop"] = area, (fi, xyxy[i])
        best = int(np.argmax(frame_scores)) if frame_scores and max(frame_scores) > 0 else len(frames) // 2
        r = results[best]
        h, w = frames[best].shape[:2]
        boxes = [{"label": r.names[int(c)], "conf": round(float(p), 2),
                  "box": [round(float(v), 4) for v in (b[0] / w, b[1] / h, b[2] / w, b[3] / h)]}
                 for c, p, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy.cpu().numpy())
                 if r.names[int(c)] in COCO_ANIMALS or r.names[int(c)] == "person" or p >= C.OBJECT_CONF]

        tags = []
        animals = [n for n in per_class if n in COCO_ANIMALS]
        species = self._species([self._crop(frames, *per_class[n]["crop"]) for n in animals])
        for name, (idx, prob) in zip(animals, species):
            e = per_class[name]
            tag = {"name": name, "kind": "animal", "conf": round(e["conf"], 3), "count": e["count"]}
            group = imagenet_group(idx)
            if group in COMPATIBLE.get(name, ()) and prob >= C.SPECIES_CONF:
                tag["species"] = pretty(self.classifier.names[idx])
                tag["group"] = group
            tags.append(tag)
        for name, e in per_class.items():
            # objects need a little more certainty than people and animals
            if name not in COCO_ANIMALS and (name == "person" or e["conf"] >= C.OBJECT_CONF):
                tags.append({"name": name, "kind": "person" if name == "person" else "object",
                             "conf": round(e["conf"], 3), "count": e["count"]})

        # no COCO animal found: look for animals outside its 10 classes (monkeys, butterflies, fish...)
        (idx, prob), = self._species([frames[best]])
        group = imagenet_group(idx)
        if group and not animals and prob >= C.ANIMAL_HINT_CONF and (
                prob >= C.ANIMAL_ONLY_CONF or self._clip_confirms(frames[best], idx, group)):
            tags.append({"name": group, "kind": "animal", "conf": round(prob, 3), "count": None,
                         "species": pretty(self.classifier.names[idx]), "group": group})
        return tags, boxes, best

    def _clip_confirms(self, frame, idx, group):
        """Ask CLIP whether the frame shows this animal rather than something generic."""
        species = pretty(self.classifier.names[idx])
        animal = self.clip.encode_prompts([f"a {species}", f"a {group}"], TEMPLATES).mean(0)
        img = self.clip.encode_images([frame])[0]
        p = softmax(100 * np.concatenate([[animal @ img / np.linalg.norm(animal)], self.negative_emb @ img]))
        return p[0] >= 0.5

    @staticmethod
    def _crop(frames, fi, box):
        f = frames[fi]
        h, w = f.shape[:2]
        x1, y1, x2, y2 = box
        px, py = (x2 - x1) * 0.1, (y2 - y1) * 0.1
        x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
        return f[y1:y2, x1:x2] if x2 - x1 > 8 and y2 - y1 > 8 else f

    def _species(self, crops):
        """ImageNet top-1 (index, probability) for each RGB crop."""
        if not crops:
            return []
        res = self.classifier.predict([cv2.cvtColor(c, cv2.COLOR_RGB2BGR) for c in crops], verbose=False)
        return [(int(r.probs.top1), float(r.probs.top1conf)) for r in res]

    # ------------------------------------------------------------------ colours
    @staticmethod
    def _colors(frame):
        small = cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.float32)
        ref_names = list(COLOR_NAMES)
        ref = np.array([COLOR_NAMES[n] for n in ref_names], np.float32)
        # compare in Lab space, which is closer to how people perceive colour differences
        lab = cv2.cvtColor(small[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
        ref_lab = cv2.cvtColor(ref[None].astype(np.uint8), cv2.COLOR_RGB2LAB)[0].astype(np.float32)
        nearest = np.argmin(((lab[:, None] - ref_lab[None]) ** 2).sum(-1), 1)
        share = np.bincount(nearest, minlength=len(ref_names)) / len(nearest)
        return [{"name": ref_names[i], "kind": "color", "conf": round(float(share[i]), 3)}
                for i in np.argsort(-share)[:2] if share[i] >= 0.25]


def caption(tags):
    """Short human-readable summary of a segment, e.g. 'Outdoors, beach: 4 people, 5 kites'."""
    def plural(t):
        n, name = t.get("count"), t.get("species") or t["name"]
        if not n or n == 1:
            return ("an " if name[0].lower() in "aeiou" else "a ") + name
        word = {"person": "people", "sheep": "sheep", "mouse": "mice", "bus": "buses"}.get(name)
        return f"{n} {word or (name + ('es' if name.endswith(('s', 'sh', 'ch')) else 's'))}"

    place = [t["name"] for t in tags if t["kind"] == "scene"][:1]
    setting = [t["name"] for t in tags if t["kind"] == "setting"][:1]
    things = [t for t in tags if t["kind"] == "animal"] + [t for t in tags if t["kind"] == "person"]
    things += sorted((t for t in tags if t["kind"] == "object"), key=lambda t: -t["conf"])[:3]
    head = ", ".join(x.capitalize() if i == 0 else x for i, x in enumerate(setting + place)) or "Scene"
    body = ", ".join(plural(t) for t in things)
    return f"{head}: {body}" if body else head
