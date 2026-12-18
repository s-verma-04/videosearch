"""Web app tests on a temporary library with one hand-made video entry (no model weights needed)."""
import importlib
import json

import cv2
import numpy as np
import pytest


@pytest.fixture()
def client(tmp_path, monkeypatch):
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
    for mod in ("engine.search", "engine.jobs", "app"):
        importlib.reload(importlib.import_module(mod))
    import app as A
    A.app.config["TESTING"] = True
    return A.app.test_client()


def test_pages_render(client):
    for url in ["/", "/library", "/tags", "/video/test-video", "/?tag=dog", "/api/status", "/api/jobs"]:
        r = client.get(url)
        assert r.status_code == 200, url
    assert b"beagle" in client.get("/video/test-video").data


def test_tag_search_and_reports(client):
    r = client.get("/api/search?tag=dog")
    assert json.loads(r.data)["results"][0]["video"] == "test-video"
    csv = client.get("/video/test-video/report.csv").data.decode()
    assert "beagle x2" in csv
    rep = json.loads(client.get("/video/test-video/report.json").data)
    assert rep["segments"][0]["caption"].startswith("Outdoors")


def test_bad_requests(client):
    assert client.get("/video/nope").status_code == 404
    assert client.get("/video/..%2Fetc/report.csv").status_code == 404
    r = client.post("/upload", data={}, headers={"X-Requested-With": "fetch"})
    assert r.status_code == 400
    from io import BytesIO
    r = client.post("/upload", data={"video": (BytesIO(b"x"), "notes.txt")},
                    headers={"X-Requested-With": "fetch"}, content_type="multipart/form-data")
    assert r.status_code == 400 and b"not a supported video" in r.data


def test_delete(client):
    assert client.post("/video/test-video/delete").status_code == 302
    assert client.get("/video/test-video").status_code == 404
