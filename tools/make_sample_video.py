"""Build the real-image sample video (data/samples/wildlife_and_places.mp4), its subtitles and
the ground truth used by  python evaluate.py ai.

Each still photo becomes a shot with a slow zoom/pan (so the frames really change), shots are
joined by hard cuts and one 1-second dissolve, and one long shot tests the 5-second splitting.
Run from the project folder:  python tools/make_sample_video.py"""
import json
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "tools" / "sample_media"
OUT = ROOT / "data" / "samples"
W, H, FPS = 960, 540, 24

# image, seconds, transition into the NEXT shot, what is in it, a query that should find it, narration
SHOTS = [
    ("kites_beach", 3, "cut", {"animals": [], "scene": "beach", "objects": ["person", "kite"]},
     "kites flying on the beach", "People fly kites at the seaside."),
    ("dog_bicycle", 3, "cut", {"animals": ["dog"], "objects": ["bicycle"]},
     "a dog sitting next to a bicycle", "A dog waits beside a bicycle."),
    ("horses", 3, "cut", {"animals": ["horse"]},
     "a herd of horses", "A group of horses grazing in a field."),
    ("temple", 3, "cut", {"animals": [], "scene": "temple or church"},
     "an old temple", "An ancient temple in China."),
    ("eagle", 3, "cut", {"animals": ["bird"]},
     "an eagle", "A bald eagle with its white head."),
    ("cat", 3, "cut", {"animals": ["cat"]},
     "a cat", "A tabby cat looks at the camera."),
    ("bus_street", 3, "cut", {"animals": [], "scene": "city street", "objects": ["bus", "person"]},
     "a bus on a city street", "A bus drives down a city street."),
    ("giraffe_zebra", 3, "cut", {"animals": ["giraffe", "zebra"]},
     "a giraffe and a zebra", "A giraffe and a zebra stand together."),
    ("baboon", 3, "cut", {"animals": ["monkey"]},
     "a monkey's face", "A close look at a mandrill."),
    ("coffee", 3, "dissolve", {"animals": [], "objects": ["cup"]},
     "a cup of coffee", "Time for a cup of coffee."),
    ("flower", 3, "cut", {"animals": [], "scene": "garden"},
     "a pink flower", "A flower in bloom."),
    ("person_dog_horse", 3, "cut", {"animals": ["dog", "horse"], "objects": ["person"]},
     "a woman with her dog and horse", "A woman with her dog and her horse."),
    ("butterfly", 3, "cut", {"animals": ["butterfly"]},
     "a butterfly", "A butterfly rests on a leaf."),
    ("rocket", 7, "cut", {"animals": [], "scene": "rocket launch"},
     "a rocket launch", "A rocket lifts off from the launch pad."),
    ("deep_space", 3, "cut", {"animals": [], "scene": "outer space"},
     "galaxies in deep space", "Thousands of galaxies in deep space."),
    ("birds_building", 3, None, {"animals": ["bird"], "objects": []},
     "birds flying over a palace", "Birds circle above an old palace."),
]
DISSOLVE = 1.0


def compose(img):
    """Fit the photo into a 16:9 frame over a blurred copy of itself."""
    h, w = img.shape[:2]
    cover = max(W / w, H / h) * 1.15
    bg = cv2.resize(img, (int(w * cover), int(h * cover)))
    y, x = (bg.shape[0] - H) // 2, (bg.shape[1] - W) // 2
    bg = cv2.GaussianBlur(bg[y:y + H, x:x + W], (0, 0), 18)
    bg = cv2.addWeighted(bg, 0.6, np.zeros_like(bg), 0.4, 0)
    fit = min(W / w, H / h)
    fg = cv2.resize(img, (int(w * fit), int(h * fit)), interpolation=cv2.INTER_AREA)
    y, x = (H - fg.shape[0]) // 2, (W - fg.shape[1]) // 2
    bg[y:y + fg.shape[0], x:x + fg.shape[1]] = fg
    return bg


def ken_burns(base, n, seed):
    rng = np.random.default_rng(seed)
    z0, z1 = (1.0, 1.12) if seed % 2 else (1.12, 1.0)
    dx, dy = rng.uniform(-25, 25, 2)
    for k in range(n):
        a = k / max(1, n - 1)
        z = z0 + (z1 - z0) * a
        m = np.float32([[z, 0, (1 - z) * W / 2 + dx * a], [0, z, (1 - z) * H / 2 + dy * a]])
        yield cv2.warpAffine(base, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def stamp(t):
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d},{int(round(t % 1 * 1000)):03d}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    video = OUT / "wildlife_and_places.mp4"
    writer = imageio_ffmpeg.write_frames(str(video), (W, H), fps=FPS, codec="libx264",
                                         macro_block_size=1,
                                         output_params=["-crf", "26", "-preset", "medium"])
    writer.send(None)
    truth, srt, t = [], [], 0.0
    pending = None  # frames of a dissolve tail to blend into the next shot
    for n, (name, secs, trans, labels, query, said) in enumerate(SHOTS):
        img = cv2.cvtColor(cv2.imread(str(MEDIA / f"{name}.jpg")), cv2.COLOR_BGR2RGB)
        frames = list(ken_burns(compose(img), int(secs * FPS), n))
        if pending is not None:  # blend the previous shot's tail over our first second
            k = len(pending)
            for j in range(k):
                a = (j + 1) / (k + 1)
                frames[j] = cv2.addWeighted(pending[j], 1 - a, frames[j], a, 0)
        start = t
        out = frames
        if trans == "dissolve":
            k = int(DISSOLVE * FPS)
            pending, out = frames[-k:], frames[:-k]
        else:
            pending = None
        for f in out:
            writer.send(np.ascontiguousarray(f))
        t += len(out) / FPS
        # the cut sits in the middle of a dissolve
        end = t + (DISSOLVE / 2 if trans == "dissolve" else 0)
        after_dissolve = n > 0 and SHOTS[n - 1][2] == "dissolve"
        truth.append({"image": name, "start": round(start + (DISSOLVE / 2 if after_dissolve else 0), 3),
                      "end": round(end, 3), "transition_after": trans, "query": query, **labels})
        srt.append(f"{n + 1}\n{stamp(start + 0.2)} --> {stamp(start + min(secs, 3) - 0.2)}\n{said}\n")
    writer.close()
    (OUT / "wildlife_and_places.srt").write_text("\n".join(srt))
    (OUT / "wildlife_and_places.truth.json").write_text(json.dumps(truth, indent=1))
    print(f"{video}  {t:.1f}s  {len(SHOTS)} shots", file=sys.stderr)


if __name__ == "__main__":
    main()
