"""Per-video CSV and JSON reports, shared by the Flask app and the Streamlit app."""
import csv
import io
import json


def report_json(meta):
    out = {k: v for k, v in meta.items() if k not in ("vectors", "lab")}
    return json.dumps(out, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def report_csv(meta):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["segment", "start_s", "end_s", "shot", "scene", "caption", "animals", "people",
                "places", "objects"])
    for s in meta["segments"]:
        def names(kind):
            return "; ".join(f"{t.get('species') or t['name']}" + (f" x{t['count']}" if t.get("count") else "")
                             for t in s["tags"] if t["kind"] == kind)
        w.writerow([s["i"], s["start"], s["end"], s["shot"], s.get("scene", 0), s["caption"],
                    names("animal"), names("person"), names("scene"), names("object")])
    return buf.getvalue()
