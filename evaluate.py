"""Measure the system against ground truth.

  python evaluate.py ai    real-photo sample video: scene cuts, animals, scenes, objects, text search
  python evaluate.py lab   synthetic shape videos: lab model (CNN+GRU) Recall@1 / Recall@5

Both build and index their test videos first if they are missing."""
import json
import subprocess
import sys

from engine import config as C
from engine import library
from engine.search import search, search_lab

SAMPLE = C.DATA / "samples"

# Written after tuning was finished and never used to tune anything: paraphrases, synonyms and
# categories that do not appear in the sample's own queries. Several shots can be correct.
HELD_OUT = [
    ("puppy", ["dog_bicycle", "person_dog_horse"]), ("zebra stripes", ["giraffe_zebra"]),
    ("animals grazing in a field", ["horses", "person_dog_horse"]), ("seaside", ["kites_beach"]),
    ("a hot drink", ["coffee"]), ("spacecraft taking off", ["rocket"]),
    ("public transport", ["bus_street"]), ("a bird of prey", ["eagle"]), ("kitten", ["cat"]),
    ("an insect", ["butterfly"]), ("primate", ["baboon"]),
    ("ancient architecture", ["temple", "birds_building"]), ("stars and galaxies", ["deep_space"]),
    ("plants in bloom", ["flower"]), ("long neck", ["giraffe_zebra"]), ("someone riding", ["person_dog_horse"]),
]
# Things that are not in the video: a good engine returns no confident result.
ABSENT = ["an elephant", "snow covered mountains", "a swimming pool", "a car accident",
          "a laptop on a desk", "fireworks at night", "a crowded football stadium", "a shark"]


def overlaps(seg, shot):
    mid = (seg["start"] + seg["end"]) / 2
    return shot["start"] <= mid < shot["end"]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def ensure_sample():
    video = SAMPLE / "wildlife_and_places.mp4"
    if not video.exists():
        subprocess.run([sys.executable, "tools/make_sample_video.py"], check=True)
    for m in library.all_videos():
        if m["name"] == video.name:
            return m["id"]
    from engine.indexer import index_video
    return index_video(video, subtitles=SAMPLE / "wildlife_and_places.srt")


def evaluate_ai():
    vid = ensure_sample()
    meta = library.load(vid)
    truth = json.loads((SAMPLE / "wildlife_and_places.truth.json").read_text())
    segs = meta["segments"]

    # 1. scene cuts (within half a second)
    true_cuts = [s["start"] for s in truth[1:]]
    found = [s[0] for s in meta["shots"][1:]]
    tp = sum(any(abs(f - t) <= 0.5 for f in found) for t in true_cuts)
    fp = sum(not any(abs(f - t) <= 0.5 for t in true_cuts) for f in found)
    cuts = prf(tp, fp, len(true_cuts) - tp)

    # 2. animals, 3. objects, 4. scene labels: compare per shot
    a_tp = a_fp = a_fn = o_tp = o_fn = sc_ok = sc_n = 0
    rows = []
    for shot in truth:
        tags = [t for s in segs if overlaps(s, shot) for t in s["tags"]]
        animals = {t["name"] for t in tags if t["kind"] == "animal"}
        animals |= {t["group"] for t in tags if t["kind"] == "animal" and t.get("group")}
        names = {t["name"] for t in tags if t["kind"] in ("animal",)}
        expected = set(shot["animals"])
        hit = {a for a in expected if a in animals}
        extra = {n for n in names if not ({n} | {t.get("group") for t in tags if t["name"] == n}) & expected}
        a_tp, a_fn, a_fp = a_tp + len(hit), a_fn + len(expected - hit), a_fp + len(extra)
        objs = {t["name"] for t in tags if t["kind"] in ("object", "person")}
        o_tp += len(set(shot.get("objects", [])) & objs)
        o_fn += len(set(shot.get("objects", [])) - objs)
        scenes = [t["name"] for t in tags if t["kind"] == "scene"]
        if shot.get("scene"):
            sc_n += 1
            sc_ok += shot["scene"] in scenes
        rows.append((shot["image"], sorted(expected), sorted(animals), scenes[:1]))
    animals = prf(a_tp, a_fp, a_fn)

    # 5. text search
    r1 = r5 = rr = 0
    misses = []
    for shot in truth:
        results, _ = search(shot["query"], video=vid, top_k=10, min_score=0)
        ranks = [i for i, r in enumerate(results) if r.video == vid and r.start < shot["end"] - 0.1
                 and r.end > shot["start"] + 0.1]
        rank = ranks[0] + 1 if ranks else None
        r1 += rank == 1
        r5 += bool(rank and rank <= 5)
        rr += 1 / rank if rank else 0
        if rank != 1:
            misses.append(f'"{shot["query"]}" -> rank {rank}, top: {results[0].caption if results else "-"}')
    n = len(truth)

    by_image = {t["image"]: t for t in truth}
    h1 = h5 = 0
    held_misses = []
    for q, targets in HELD_OUT:
        results, _ = search(q, video=vid, top_k=10, min_score=0)
        ok = [any(r.video == vid and r.start < by_image[t]["end"] - 0.1 and r.end > by_image[t]["start"] + 0.1
                  for t in targets) for r in results]
        h1 += bool(ok and ok[0])
        h5 += any(ok[:5])
        if not (ok and ok[0]):
            held_misses.append(f'"{q}" -> top: {results[0].caption if results else "-"}')
    quiet = sum(not search(q, video=vid)[0] for q in ABSENT)

    print(f"Sample video: {meta['duration']:.0f}s, {len(truth)} shots, indexed in {meta['index_seconds']}s\n")
    print("Per shot (expected animals | found animals | top scene label):")
    for img, exp, got, sc in rows:
        print(f"  {img:18s} {', '.join(exp) or '-':18s} | {', '.join(got) or '-':28s} | {', '.join(sc) or '-'}")
    print()
    print(f"Scene-cut detection   precision {cuts[0]:.0%}  recall {cuts[1]:.0%}  F1 {cuts[2]:.0%}")
    print(f"Animal detection      precision {animals[0]:.0%}  recall {animals[1]:.0%}  F1 {animals[2]:.0%}")
    print(f"Object/person recall  {o_tp / max(1, o_tp + o_fn):.0%}")
    print(f"Scene label accuracy  {sc_ok}/{sc_n}")
    print(f"Text search           Recall@1 {r1 / n:.0%}  Recall@5 {r5 / n:.0%}  MRR {rr / n:.2f}  ({n} queries)")
    for m in misses:
        print("   not first:", m)
    print(f"Held-out queries      Recall@1 {h1 / len(HELD_OUT):.0%}  Recall@5 {h5 / len(HELD_OUT):.0%}"
          f"  ({len(HELD_OUT)} queries)")
    for m in held_misses:
        print("   not first:", m)
    print(f"Absent things         {quiet}/{len(ABSENT)} queries correctly return no result")


def evaluate_lab():
    truth_file = C.DATA / "samples" / "shapes_truth.json"
    if not truth_file.exists():
        subprocess.run([sys.executable, "tools/make_demo_videos.py"], check=True)
    truth = json.loads(truth_file.read_text())
    ids = {m["name"]: m["id"] for m in library.all_videos()}
    r1 = r5 = total = 0
    for video, scenes in truth.items():
        for i, (c, s, d) in enumerate(scenes):
            hits, _ = search_lab(f"{c} {s} moving {d}", top_k=5)
            found = [h.video == ids[video] and round(h.start) == i * 2 for h in hits]
            r1 += bool(found and found[0])
            r5 += any(found)
            total += 1
    print(f"Lab model: queries {total}  Recall@1 {r1 / total:.1%}  Recall@5 {r5 / total:.1%}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "ai"
    {"ai": evaluate_ai, "lab": evaluate_lab}[what]()
