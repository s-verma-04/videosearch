"""Create three synthetic 'moving shapes' videos for the lab model, with subtitles and ground
truth (data/samples/shapes_truth.json), and add them to the library.
Run from the project folder:  python tools/make_demo_videos.py"""
import json
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.config import DATA  # noqa: E402
from engine.indexer import index_video  # noqa: E402
from engine.synth import CLASSES, make_clip  # noqa: E402

OUT = DATA / "samples"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    order = rng.permutation(len(CLASSES))
    truth = {}
    for v in range(3):
        name = f"shapes_demo{v + 1}.mp4"
        scenes = [CLASSES[i] for i in order[v * 8:(v + 1) * 8]]
        writer = imageio_ffmpeg.write_frames(str(OUT / name), (256, 256), fps=12, codec="libx264",
                                             macro_block_size=16)
        writer.send(None)
        srt = []
        for n, (c, s, d) in enumerate(scenes):
            # each scene: 24 frames = 2 seconds, the lab model's window length
            for frame in make_clip(c, s, d, rng, frames=24):
                writer.send(np.ascontiguousarray(cv2.resize(frame, (256, 256))))
            srt.append(f"{n + 1}\n00:00:{n * 2:02d},000 --> 00:00:{n * 2 + 2:02d},000\n"
                       f"Now you can see a {c} {s} travelling {d}.\n")
        writer.close()
        (OUT / f"{name}.srt").write_text("\n".join(srt))
        truth[name] = scenes
        vid = index_video(OUT / name, subtitles=OUT / f"{name}.srt", lab=True)
        print(name, "->", vid)
    (OUT / "shapes_truth.json").write_text(json.dumps(truth))


if __name__ == "__main__":
    main()
