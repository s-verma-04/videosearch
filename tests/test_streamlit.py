"""Streamlit app tests on a temporary library with one hand-made video entry (no model weights needed)."""
import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.fixture()
def app(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("VS_DATA", str(tmp_path))
    import engine.config as C
    importlib.reload(C)
    import engine.library as L
    importlib.reload(L)
    vid = "test-video"
    (tmp_path / "videos").mkdir()
    (tmp_path / "videos" / "test-video.mp4").write_bytes(b"\x00" * 16)
    tags = [{"name": "dog", "kind": "animal", "conf": 0.9, "count": 2, "species": "beagle", "group": "dog"},
            {"name": "beach", "kind": "scene", "conf": 0.8}]
    meta = {"id": vid, "name": "test.mp4", "file": "test-video.mp4", "digest": "x", "added": "2026-01-01T00:00:00",
            "index_seconds": 1, "has_subtitles": True, "duration": 4.0, "fps": 25, "width": 640, "height": 360,
            "frames": 100, "shots": [[0, 4]], "scenes": [{"scene": 0, "start": 0, "end": 4, "label": "beach"}],
            "segments": [{"i": 0, "start": 0, "end": 4, "shot": 0, "scene": 0, "thumb": "0000.jpg",
                          "caption": "Outdoors, beach: 2 beagles", "tags": tags,
                          "boxes": [{"label": "dog", "conf": 0.9, "box": [0.1, 0.1, 0.5, 0.5]}]}],
            "summary": {"animal": {"dog": {"segments": 1, "max_count": 2, "species": ["beagle"],
                                           "times": [[0, 4]], "conf": 0.9}}}}
    L.save(vid, meta, np.ones((1, 512), np.float32) / np.sqrt(512), None,
           [{"start": 0.5, "end": 2, "text": "The dogs play on the sand"}])
    cv2.imwrite(str(L.folder(vid) / "thumbs" / "0000.jpg"), np.zeros((18, 32, 3), np.uint8))
    for mod in ("engine.search", "engine.jobs", "engine.reports"):
        importlib.reload(importlib.import_module(mod))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_every_page_renders(app):
    for page in ["Library", "Video", "What's inside", "Search"]:
        app.radio(key="nav").set_value(page).run()
        assert not app.exception, (page, app.exception)
    assert "test.mp4" in [h.value for h in app.header] or app.session_state.page == "Search"


def test_browse_label_and_play(app):
    app.radio(key="nav").set_value("What's inside").run()
    app.button(key="browse_animal_dog").click().run()
    assert not app.exception, app.exception
    assert app.session_state.page == "Search"
    assert any("dog" in h.value for h in app.subheader)
    assert app.session_state.play["video"] == "test-video"
    assert app.session_state.play["boxes"][0]["label"] == "dog"


def test_video_page_reports(app):
    app.radio(key="nav").set_value("Video").run()
    assert not app.exception, app.exception
    assert app.header[0].value == "test.mp4"
