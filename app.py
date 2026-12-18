"""Web app:  python app.py  ->  http://127.0.0.1:5000"""
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from flask import (Flask, Response, abort, jsonify, redirect, render_template, request,
                   send_from_directory, url_for)
from werkzeug.utils import secure_filename

from engine import config as C
from engine import jobs, library
from engine.lab_backend import lab_available
from engine.reports import report_csv, report_json
from engine.search import fmt_time, safe_query, search, search_lab, tag_index, transcript_hits
from engine.weights import ready

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 ** 3  # 4 GB uploads
app.jinja_env.filters["tc"] = fmt_time
app.jinja_env.filters["by_frequency"] = lambda d: sorted(d.items(), key=lambda kv: -kv[1]["segments"])

EXAMPLES = ["a dog", "kites on the beach", "two animals", "a city street with a bus",
            "a rocket launch", "a bird", "people outdoors", "a monkey"]
KIND_LABELS = {"animal": "Animals", "person": "People", "scene": "Places", "setting": "Setting",
               "object": "Objects", "color": "Colours"}


@app.context_processor
def globals_():
    return {"models_ready": all(ready().values()), "kind_labels": KIND_LABELS,
            "n_videos": len(library.ids()), "library_file": lambda vid: library.load(vid)["file"]}


def _results_json(results):
    return [{"video": r.video, "name": r.name, "start": r.start, "end": r.end, "score": r.score,
             "clip": r.clip, "caption": r.caption, "reasons": r.reasons, "thumb": r.thumb,
             "boxes": r.boxes, "tags": r.tags} for r in results]


# ------------------------------------------------------------------ search
@app.get("/")
def home():
    q = safe_query(request.args.get("q"))
    mode = "lab" if request.args.get("mode") == "lab" else "smart"
    video = request.args.get("video") or None
    kind = request.args.get("kind") or None
    tag = request.args.get("tag") or None
    videos = library.all_videos()
    ctx = dict(q=q, mode=mode, video=video, kind=kind, tag=tag, videos=videos, examples=EXAMPLES,
               results=None, concepts=[], spoken=[], message="", lab_ready=lab_available())
    if not (q or tag):
        return render_template("search.html", **ctx)
    try:
        if mode == "lab":
            results, unknown = search_lab(q, video)
            if unknown:
                ctx["message"] = ("The lab model only knows colours, shapes and the directions "
                                  "left, right, up and down. Unknown words: " + ", ".join(unknown))
        else:
            results, concepts = search(q, video=video, kind=kind, tag=tag)
            ctx["concepts"] = concepts
            ctx["spoken"] = transcript_hits(q, video) if q else []
    except Exception as e:
        ctx["message"] = f"Search failed: {e}"
        results = []
    ctx["results"] = results
    return render_template("search.html", **ctx)


@app.post("/search/image")
def search_image():
    f = request.files.get("image")
    if not f or not f.filename:
        return redirect(url_for("home"))
    data = np.frombuffer(f.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return render_template("search.html", q="", mode="smart", video=None, kind=None, tag=None,
                               videos=library.all_videos(), examples=EXAMPLES, results=None,
                               concepts=[], spoken=[], lab_ready=lab_available(),
                               message="That file is not an image. Choose a JPG, PNG or WebP picture.")
    results, _ = search(image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), video=request.form.get("video") or None)
    return render_template("search.html", q="", mode="smart", video=None, kind=None, tag=None,
                           videos=library.all_videos(), examples=EXAMPLES, results=results, concepts=[],
                           spoken=[], lab_ready=lab_available(), image_query=secure_filename(f.filename),
                           message="")


@app.get("/api/search")
def api_search():
    q = safe_query(request.args.get("q"))
    if request.args.get("mode") == "lab":
        results, _ = search_lab(q, request.args.get("video"))
    else:
        results, _ = search(q, video=request.args.get("video"), kind=request.args.get("kind"),
                            tag=request.args.get("tag"))
    return jsonify(query=q, results=_results_json(results))


# ------------------------------------------------------------------ library
@app.get("/library")
def library_page():
    return render_template("library.html", videos=library.all_videos(), jobs=jobs.active())


@app.post("/upload")
def upload():
    files = [f for f in request.files.getlist("video") if f and f.filename]
    srt = request.files.get("subtitles")
    if not files:
        return _upload_error("Choose a video file first.")
    tmp = None
    submitted = []
    for f in files:
        name = secure_filename(f.filename) or "video.mp4"
        if not name.lower().endswith(C.VIDEO_EXTS):
            return _upload_error(f"{name} is not a supported video. Use MP4, WebM, MOV, MKV, AVI or M4V.")
        tmp = Path(tempfile.mkdtemp(prefix="vs_"))
        path = tmp / name
        f.save(path)
        subs = None
        if srt and srt.filename and len(files) == 1:
            sname = secure_filename(srt.filename)
            if not sname.lower().endswith(C.SUB_EXTS):
                return _upload_error("Subtitles must be an .srt or .vtt file.")
            subs = tmp / sname
            srt.save(subs)
        submitted.append(jobs.submit("index", f.filename, path, subs, cleanup_dir=tmp,
                                     lab=bool(request.form.get("lab")) and lab_available()))
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify(jobs=submitted)
    return redirect(url_for("library_page"))


def _upload_error(msg):
    if request.headers.get("X-Requested-With") == "fetch":
        return jsonify(error=msg), 400
    return render_template("library.html", videos=library.all_videos(), jobs=jobs.active(), message=msg), 400


@app.get("/api/jobs")
def api_jobs():
    return jsonify(jobs=jobs.active())


@app.get("/api/jobs/<job_id>")
def api_job(job_id):
    j = jobs.get(job_id)
    return jsonify(j) if j else (jsonify(error="unknown job"), 404)


@app.get("/api/status")
def api_status():
    return jsonify(models=ready(), videos=len(library.ids()), lab_model=lab_available())


# ------------------------------------------------------------------ one video
def _meta_or_404(vid):
    try:
        return library.load(vid)
    except KeyError:
        abort(404)


@app.get("/video/<vid>")
def video_page(vid):
    meta = _meta_or_404(vid)
    start = request.args.get("t", type=float) or 0
    seg_js = [{"start": s["start"], "end": s["end"], "boxes": s.get("boxes", [])} for s in meta["segments"]]
    return render_template("video.html", v=meta, seg_js=seg_js, start=start)


@app.post("/video/<vid>/delete")
def delete_video(vid):
    _meta_or_404(vid)
    library.delete(vid)
    return redirect(url_for("library_page"))


@app.post("/video/<vid>/reindex")
def reindex_video(vid):
    meta = _meta_or_404(vid)
    jobs.submit("reindex", meta["name"], video_id=vid)
    return redirect(url_for("library_page"))


@app.post("/video/<vid>/subtitles")
def add_subtitles(vid):
    _meta_or_404(vid)
    f = request.files.get("subtitles")
    if not f or not secure_filename(f.filename).lower().endswith(C.SUB_EXTS):
        return redirect(url_for("video_page", vid=vid))
    from engine.media import parse_subtitles
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / secure_filename(f.filename)
        f.save(p)
        library.save_subtitles(vid, parse_subtitles(p))
    return redirect(url_for("video_page", vid=vid))


@app.get("/video/<vid>/report.<fmt>")
def report(vid, fmt):
    meta = _meta_or_404(vid)
    if fmt == "json":
        return Response(report_json(meta), mimetype="application/json",
                        headers={"Content-Disposition": f"attachment; filename={vid}-report.json"})
    if fmt != "csv":
        abort(404)
    return Response(report_csv(meta), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={vid}-report.csv"})


# ------------------------------------------------------------------ browse
@app.get("/tags")
def tags_page():
    return render_template("tags.html", index=tag_index())


# ------------------------------------------------------------------ files
@app.get("/media/<path:name>")
def media(name):
    return send_from_directory(C.VIDEOS, name, conditional=True)


@app.get("/thumb/<vid>/<name>")
def thumb(vid, name):
    try:
        d = library.folder(vid) / "thumbs"
    except KeyError:
        abort(404)
    return send_from_directory(d, name, max_age=3600)


@app.errorhandler(413)
def too_big(_):
    return _upload_error("That file is larger than 4 GB. Trim or compress it, then upload again.")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Open http://127.0.0.1:{port}")
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False, threaded=True)
