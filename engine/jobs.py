"""Background indexing: uploads go into a queue and one worker thread processes them, so the
web page stays responsive and shows live progress."""
import queue
import shutil
import threading
import time
import traceback
import uuid

_jobs = {}
_queue = queue.Queue()
_lock = threading.Lock()
_worker = None


def submit(kind, name, path=None, subtitles=None, video_id=None, cleanup_dir=None, lab=False):
    job = {"id": uuid.uuid4().hex[:10], "kind": kind, "name": name, "status": "queued",
           "progress": 0.0, "message": "Waiting", "video": video_id, "error": None,
           "created": time.time(), "lab": lab}
    with _lock:
        _jobs[job["id"]] = job
    _queue.put((job["id"], path, subtitles, cleanup_dir))
    _ensure_worker()
    return job["id"]


def get(job_id):
    with _lock:
        j = _jobs.get(job_id)
        return dict(j) if j else None


def active():
    with _lock:
        cutoff = time.time() - 600
        return [dict(j) for j in _jobs.values() if j["status"] in ("queued", "running")
                or j["created"] > cutoff]


def _ensure_worker():
    global _worker
    if _worker is None or not _worker.is_alive():
        _worker = threading.Thread(target=_run, daemon=True, name="indexer")
        _worker.start()


def _set(job_id, **kw):
    with _lock:
        _jobs[job_id].update(kw)


def _run():
    from .indexer import index_video, reindex
    while True:
        job_id, path, subtitles, cleanup_dir = _queue.get()
        job = get(job_id)
        _set(job_id, status="running", message="Starting")

        def progress(fraction, message=""):
            _set(job_id, progress=round(float(fraction), 3), message=message)

        try:
            if job["kind"] == "reindex":
                vid = reindex(job["video"], progress)
            else:
                vid = index_video(path, job["name"], subtitles, progress, lab=job["lab"])
            _set(job_id, status="done", progress=1.0, message="Done", video=vid)
        except Exception as e:  # report the failure in the UI instead of killing the worker
            traceback.print_exc()
            _set(job_id, status="error", error=str(e) or type(e).__name__, message="Failed")
        finally:
            if cleanup_dir:
                shutil.rmtree(cleanup_dir, ignore_errors=True)
            _queue.task_done()
