"""Hybrid search over the library.

Smart mode combines three signals for every segment:
  1. CLIP similarity between the query text (or an example image) and the segment keyframes
  2. detected labels: animals, species, people, objects, scenes named in the query
     (with synonyms, plurals and counts such as "two dogs")
  3. subtitles: TF-IDF match of the query against what is said during the segment
Lab mode uses our own CNN+GRU model (synthetic coloured shapes only)."""
import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import library
from .vocab import (COCO_CLASSES, GROUP_ALIASES, IMAGENET_GROUPS, LIGHT, NUMBERS, SCENES, SETTING,
                    STOPWORDS, SYNONYMS, singular, words)

KNOWN_LABELS = (set(COCO_CLASSES) | {g for _, _, g in IMAGENET_GROUPS} | set(SCENES) | set(SETTING)
                | set(LIGHT) | {a for v in GROUP_ALIASES.values() for a in v})

# CLIP cosine similarity -> 0..1 relevance (calibrated on the sample library, see evaluate.py)
TEXT_SIM = (0.12, 0.30)
IMAGE_SIM = (0.50, 0.90)
W_CLIP, W_TAGS, W_SPEECH = 0.55, 0.45, 0.30
MIN_SCORE = 0.30


@dataclass
class Concept:
    name: str                 # canonical label, e.g. "dog" (also for "puppies")
    count: int | None = None  # "two dogs" -> 2
    weak: bool = False        # colours and settings count less


@dataclass
class Result:
    video: str
    name: str
    start: float
    end: float
    score: float
    clip: float
    thumb: str
    caption: str
    reasons: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    segment: int = 0


# ------------------------------------------------------------------ query understanding
def tag_terms(tag):
    """Every word or phrase a tag answers to."""
    terms = {tag["name"]}
    if tag.get("species"):
        terms.add(tag["species"].lower())
        terms.update(singular(w) for w in words(tag["species"]))
    if tag.get("group"):
        terms.add(tag["group"])
        terms.update(GROUP_ALIASES.get(tag["group"], []))
    terms.update(GROUP_ALIASES.get(tag["name"], []))
    if tag["kind"] == "animal":
        terms.add("animal")
    return terms


def vocabulary(videos):
    """Every label the engine can recognise, so that a query for something detectable that is
    not in the library ("an elephant") correctly gets no label support."""
    vocab = {"animal"} | KNOWN_LABELS
    for v in videos:
        for s in v["segments"]:
            for t in s["tags"]:
                vocab |= tag_terms(t)
    vocab |= set(SYNONYMS.values())
    return vocab


def parse_query(query, vocab):
    """Find the labels a query talks about. 'two puppies on a beach' -> dog (count 2), beach."""
    toks = [singular(w) for w in words(query)]
    toks = [SYNONYMS.get(w, w) for w in toks]
    concepts, i, pending_count = [], 0, None
    while i < len(toks):
        w = toks[i]
        if w.isdigit() or (w in NUMBERS and w not in ("a", "an")):
            pending_count = int(w) if w.isdigit() else NUMBERS[w]
            i += 1
            continue
        for n in (3, 2, 1):
            phrase = " ".join(toks[i:i + n])
            phrase = SYNONYMS.get(phrase, phrase)
            if len(toks[i:i + n]) == n and phrase in vocab and phrase not in STOPWORDS:
                weak = phrase in {"red", "orange", "yellow", "green", "blue", "purple", "pink", "brown",
                                  "white", "gray", "black", "indoors", "outdoors", "daytime", "night"}
                if not any(c.name == phrase for c in concepts):
                    concepts.append(Concept(phrase, pending_count, weak))
                i += n
                pending_count = None
                break
        else:
            i += 1
    return concepts


def match_concept(concept, tags):
    """0..1: how well a segment's tags satisfy one concept, plus a short reason."""
    best, why = 0.0, ""
    for t in tags:
        if concept.name not in tag_terms(t):
            continue
        s = min(1.0, 0.4 + t["conf"])
        label = t.get("species") or t["name"]
        if concept.count and t.get("count"):
            s *= 1.0 if t["count"] == concept.count else 0.6
        if s > best:
            n = f"{t['count']}x " if t.get("count") and t["count"] > 1 else ""
            best, why = s, f"{n}{label} ({t['conf']:.0%})"
    return best, why


# ------------------------------------------------------------------ subtitles
def speech_scores(query, videos):
    """TF-IDF score of every subtitle cue -> {(video id, cue index): score}, plus the cues."""
    cues = [(v["id"], i, c) for v in videos for i, c in enumerate(v.get("subtitles") or [])]
    if not cues or not words(query):
        return {}, cues
    vec = TfidfVectorizer(stop_words="english")
    try:
        m = vec.fit_transform([c["text"] for _, _, c in cues])
    except ValueError:
        return {}, cues
    s = (m @ vec.transform([query]).T).toarray().ravel()
    return {(cues[k][0], cues[k][1]): float(s[k]) for k in np.nonzero(s > 0)[0]}, cues


def transcript_hits(query, video=None, top_k=6):
    videos = [v for v in library.all_videos() if not video or v["id"] == video]
    scores, cues = speech_scores(query, videos)
    names = {v["id"]: v["name"] for v in videos}
    hits = [{"video": vid, "name": names[vid], "score": scores[(vid, i)], **c}
            for vid, i, c in cues if scores.get((vid, i), 0) > 0]
    return sorted(hits, key=lambda h: -h["score"])[:top_k]


# ------------------------------------------------------------------ search
def _rel(sim, lo_hi):
    lo, hi = lo_hi
    return float(np.clip((sim - lo) / (hi - lo), 0, 1))


def search(query="", image=None, video=None, kind=None, tag=None, top_k=24, min_score=MIN_SCORE):
    """Return (results, concepts). `image` is an RGB array for search-by-example."""
    videos = [v for v in library.all_videos() if v.get("vectors") is not None]
    if video:
        videos = [v for v in videos if v["id"] == video]
    if not videos:
        return [], []

    qvec, sim_range = None, TEXT_SIM
    if image is not None:
        from .clip_model import get_clip
        qvec, sim_range = get_clip().encode_images([image])[0], IMAGE_SIM
    elif query.strip():
        from .clip_model import get_clip
        qvec = get_clip().encode_query(query.strip())
    concepts = parse_query(query, vocabulary(videos)) if query.strip() and image is None else []
    speech, _ = speech_scores(query, videos) if query.strip() and image is None else ({}, [])

    results = []
    for v in videos:
        sims = v["vectors"] @ qvec if qvec is not None else np.zeros(len(v["segments"]))
        cues = v.get("subtitles") or []
        for s, sim in zip(v["segments"], sims):
            tags = s["tags"]
            if tag and not any(tag in tag_terms(t) for t in tags):
                continue
            if kind and not any(t["kind"] == kind for t in tags):
                continue
            reasons = []
            clip_rel = _rel(float(sim), sim_range) if qvec is not None else 0.0
            score = clip_rel
            if concepts:
                parts = []
                for c in concepts:
                    m, why = match_concept(c, tags)
                    parts.append((m, 0.5 if c.weak else 1.0))
                    if why:
                        reasons.append(why)
                tag_score = sum(m * w for m, w in parts) / sum(w for _, w in parts)
                # labels only count fully when CLIP also sees the scene as related, and colours or
                # settings alone ("at night", "blue") are weak evidence
                gate = 0.5 + 0.5 * min(1.0, clip_rel / 0.5)
                score = W_CLIP * clip_rel + W_TAGS * max(w for _, w in parts) * tag_score * gate
            # best-matching subtitle cue that overlaps this segment
            sp, said = max(((speech.get((v["id"], i), 0), c["text"]) for i, c in enumerate(cues)
                            if c["start"] < s["end"] and c["end"] > s["start"]),
                           key=lambda x: x[0], default=(0, ""))
            if sp > 0:
                score += W_SPEECH * min(1.0, sp * 2)
                reasons.append(f'said: "{said}"')
            if tag and qvec is None:  # browsing a tag: order by detection confidence
                score = max(t["conf"] for t in tags if tag in tag_terms(t))
            results.append(Result(v["id"], v["name"], s["start"], s["end"], round(min(score, 1.0), 4),
                                  round(float(sim), 4), f"{v['id']}/{s['thumb']}", s["caption"], reasons,
                                  tags, s.get("boxes", []), s["i"]))
    results = _merge_same_shot(results, videos)
    results.sort(key=lambda r: -r.score)
    if not tag:
        results = [r for r in results if r.score >= min_score]
    return results[:top_k], concepts


def _merge_same_shot(results, videos):
    """Neighbouring segments of the same shot usually match together: keep the best one,
    stretched over the whole matching stretch."""
    shot = {(v["id"], s["i"]): s["shot"] for v in videos for s in v["segments"]}
    out, last = [], None
    for r in sorted(results, key=lambda r: (r.video, r.start)):
        if (last and last.video == r.video and shot[(r.video, r.segment)] == shot[(last.video, last.segment)]
                and abs(last.end - r.start) < 0.05 and abs(last.score - r.score) < 0.08):
            keep = last if last.score >= r.score else r
            keep.start, keep.end = min(last.start, r.start), max(last.end, r.end)
            out[-1] = last = keep
            continue
        out.append(r)
        last = r
    return out


def search_lab(query, video=None, top_k=12):
    """Search with the lab model (coloured shapes moving left/right/up/down)."""
    from .lab_backend import get_lab
    lab = get_lab()
    q = lab.encode_text(query)
    hits = []
    for v in library.all_videos():
        if video and v["id"] != video or v.get("lab") is None:
            continue
        for (start, end), score in zip(v["lab"]["times"], v["lab"]["vectors"] @ q):
            if score >= lab.min_score:
                seg = next((s for s in v["segments"] if s["start"] <= start + 0.01 < s["end"]), v["segments"][0])
                hits.append(Result(v["id"], v["name"], float(start), float(end), round(float(score), 4),
                                   round(float(score), 4), f"{v['id']}/{seg['thumb']}", seg["caption"],
                                   [f"lab model similarity {score:.2f}"], [], [], seg["i"]))
    hits.sort(key=lambda r: -r.score)
    unknown = lab.unknown_words(query)
    return hits[:top_k], unknown


# ------------------------------------------------------------------ browsing
def tag_index():
    """{kind: [(name, n_videos, n_segments, best example)]} over the whole library."""
    agg = {}
    for v in library.all_videos():
        for s in v["segments"]:
            for t in s["tags"]:
                e = agg.setdefault(t["kind"], {}).setdefault(t["name"], {"videos": set(), "segments": 0,
                                                                  "best": None, "species": set()})
                e["videos"].add(v["id"])
                e["segments"] += 1
                if t.get("species") and t["species"].lower() != t["name"]:
                    e["species"].add(t["species"])
                if e["best"] is None or t["conf"] > e["best"][0]:
                    e["best"] = (t["conf"], f"{v['id']}/{s['thumb']}")
    order = ["animal", "person", "scene", "setting", "object", "color"]
    return {k: sorted(((n, len(e["videos"]), e["segments"], e["best"][1], sorted(e["species"]))
                       for n, e in agg[k].items()), key=lambda x: -x[2])
            for k in order if k in agg}


def fmt_time(t):
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def safe_query(q):
    return re.sub(r"\s+", " ", (q or "")).strip()[:200]
