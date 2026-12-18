"""Fast tests that need no AI model weights:  python -m pytest -q"""
import json

import numpy as np
import pytest

from engine import config as C
from engine.analyzer import caption
from engine.media import parse_subtitles
from engine.search import Concept, match_concept, parse_query, vocabulary
from engine.shots import CutDetector
from engine.synth import make_clip
from engine.vocab import imagenet_group, singular


def frames_with_cuts(colors, seconds=2.0, fps=8, noise=8):
    """Plain colour shots with a little noise and a moving square, joined by hard cuts."""
    rng = np.random.default_rng(0)
    out = []
    for c in colors:
        for k in range(int(seconds * fps)):
            f = np.clip(np.full((90, 160, 3), c, np.int16) + rng.integers(-noise, noise, (90, 160, 3)), 0, 255)
            f = f.astype(np.uint8)
            x = 10 + k * 5
            f[30:60, x:x + 30] = 255 - np.array(c, np.uint8)
            out.append(f)
    return out, fps


def run_detector(frames, fps):
    d = CutDetector(fps)
    cuts = [c for i, f in enumerate(frames) if (c := d.update(f, i / fps)) is not None]
    end = d.finish()
    return cuts + ([end] if end is not None else [])


def test_hard_cuts_found():
    frames, fps = frames_with_cuts([(200, 30, 30), (30, 160, 40), (40, 60, 200), (220, 210, 60)])
    cuts = run_detector(frames, fps)
    assert [round(c) for c in cuts] == [2, 4, 6]


def test_no_cuts_in_a_single_moving_shot():
    frames, fps = frames_with_cuts([(90, 120, 150)], seconds=6)
    assert run_detector(frames, fps) == []


def test_dissolve_gives_one_cut_in_the_middle():
    a, fps = frames_with_cuts([(200, 40, 40)], seconds=3)
    b, _ = frames_with_cuts([(40, 60, 210)], seconds=3)
    k = fps  # one-second dissolve
    mix = [((1 - (j + 1) / (k + 1)) * a[-k + j] + (j + 1) / (k + 1) * b[j]).astype(np.uint8) for j in range(k)]
    frames = a[:-k] + mix + b[k:]
    cuts = run_detector(frames, fps)
    assert len(cuts) == 1 and abs(cuts[0] - 2.5) <= 0.5


def test_synthetic_shape_clips_have_cuts():
    rng = np.random.default_rng(1)
    clips = [make_clip("red", "circle", "left", rng, 16), make_clip("blue", "square", "up", rng, 16)]
    frames = [f for c in clips for f in c]
    assert len(run_detector(frames, 8)) == 1


def test_subtitles_srt_and_vtt(tmp_path):
    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:01,500 --> 00:00:03,000\n<i>Hello</i> there\n\n2\n00:01:00,000 --> 00:01:02,250\nA dog barks\n")
    vtt = tmp_path / "a.vtt"
    vtt.write_text("WEBVTT\n\n00:01.000 --> 00:02.500\n<v Ann>Look, a cat!\n")
    assert parse_subtitles(srt) == [{"start": 1.5, "end": 3.0, "text": "Hello there"},
                                    {"start": 60.0, "end": 62.25, "text": "A dog barks"}]
    assert parse_subtitles(vtt) == [{"start": 1.0, "end": 2.5, "text": "Look, a cat!"}]


def test_query_understanding():
    vocab = vocabulary([])
    names = lambda q: [(c.name, c.count) for c in parse_query(q, vocab)]
    assert names("two puppies on the beach") == [("dog", 2), ("beach", None)]
    assert names("3 horses") == [("horse", 3)]
    assert names("kittens indoors") == [("cat", None), ("indoors", None)]
    assert names("an elephant") == [("elephant", None)]
    assert names("rocket launch") == [("rocket launch", None)]


def test_concept_matching_species_groups_and_counts():
    tags = [{"name": "dog", "kind": "animal", "conf": 0.9, "count": 2, "species": "golden retriever",
             "group": "dog"},
            {"name": "monkey", "kind": "animal", "conf": 0.7, "species": "baboon", "group": "monkey"}]
    assert match_concept(Concept("dog"), tags)[0] == 1.0
    assert match_concept(Concept("retriever"), tags)[0] > 0.9
    assert match_concept(Concept("primate"), tags)[0] > 0.9
    assert match_concept(Concept("animal"), tags)[0] > 0.9
    assert match_concept(Concept("dog", 3), tags)[0] < match_concept(Concept("dog", 2), tags)[0]
    assert match_concept(Concept("cat"), tags)[0] == 0


def test_imagenet_groups_and_plurals():
    assert imagenet_group(207) == "dog" and imagenet_group(372) == "monkey"
    assert imagenet_group(323) == "butterfly" and imagenet_group(500) is None
    assert singular("horses") == "horse" and singular("butterflies") == "butterfly"
    assert singular("buses") == "bus" and singular("grass") == "grass"


def test_caption():
    tags = [{"name": "outdoors", "kind": "setting", "conf": .9}, {"name": "beach", "kind": "scene", "conf": .8},
            {"name": "person", "kind": "person", "conf": .9, "count": 4},
            {"name": "dog", "kind": "animal", "conf": .9, "count": 1, "species": "beagle"}]
    assert caption(tags) == "Outdoors, beach: a beagle, 4 people"


def test_config_sane():
    assert C.MIN_SHOT_SECONDS < C.MAX_SEGMENT_SECONDS
    assert 0 < C.DET_CONF < 1 and C.LAB_SEGMENT_SECONDS == 2.0
