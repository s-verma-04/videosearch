"""Footage Finder on Streamlit:  streamlit run streamlit_app.py

The same engine as the Flask app (app.py): search, library, per-video pages and a label browser.
Indexing runs in the engine's background worker, so it keeps going while you use other pages."""
import hashlib
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from engine import config as C
from engine import jobs, library
from engine.lab_backend import lab_available
from engine.reports import report_csv, report_json
from engine.search import fmt_time, safe_query, search, search_lab, tag_index, transcript_hits
from engine.weights import ready

st.set_page_config(page_title="Footage Finder", page_icon="🎞️", layout="wide")

EXAMPLES = ["a dog", "kites on the beach", "two animals", "a city street with a bus",
            "a rocket launch", "a bird", "people outdoors", "a monkey"]
KIND_LABELS = {"animal": "Animals", "person": "People", "scene": "Places", "setting": "Setting",
               "object": "Objects", "color": "Colours"}
KIND_COLORS = {"animal": "orange", "person": "violet", "scene": "green", "setting": "blue",
               "object": "gray", "color": "gray"}
SCENE_PALETTE = ["#3b82c4", "#d08c2b", "#2f9e7a", "#b4568c", "#6c63c7", "#c4543b", "#5c8f2f", "#2a9bb0"]
BOX_COLORS = [(46, 160, 67), (217, 119, 6), (59, 130, 246), (219, 39, 119), (124, 58, 237)]
PAGES = ["Search", "Library", "Video", "What's inside"]


def _setting(name, default=""):
    """Read a setting from the environment or from Streamlit secrets."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        return str(st.secrets.get(name, default))
    except Exception:  # no secrets file
        return default


# Set VS_READ_ONLY=1 (env or secrets) for a public demo where visitors cannot add or remove videos.
READ_ONLY = _setting("VS_READ_ONLY", "0").lower() in ("1", "true", "yes")
MAX_UPLOAD_MB = int(_setting("VS_MAX_UPLOAD_MB", "200"))


# ------------------------------------------------------------------ state helpers
ss = st.session_state
ss.setdefault("page", "Search")
ss.setdefault("q", "")
ss.setdefault("tag", None)
ss.setdefault("video_filter", "")
ss.setdefault("open_video", None)
ss.setdefault("play", None)          # {"video", "start", "end", "boxes", "thumb", "label"}
ss.setdefault("seen_jobs", set())
# Streamlit forgets a widget's value on runs where the widget is not drawn (another page);
# writing it back keeps the search box and filters when you come back to Search.
for _k in ("q", "mode", "video_filter", "kind", "open_video"):
    if _k in ss:
        ss[_k] = ss[_k]


def go(page, **kw):
    """Button callback: switch page and set state before the next run draws anything."""
    ss.page = page
    ss.nav = page
    for k, v in kw.items():
        ss[k] = v


def play(video, start, end, boxes=None, thumb=None, label=""):
    ss.play = {"video": video, "start": float(start), "end": float(end), "boxes": boxes or [],
               "thumb": thumb, "label": label}


def play_range(key, vid, ranges, label):
    """Pills callback: play the chosen time range, then clear the selection."""
    choice = ss.get(key)
    if choice in ranges:
        play(vid, *ranges[choice], [], None, label)
    ss[key] = None


def remove_video(vid):
    library.delete(vid)
    ss.play = None
    ss.open_video = None


def reanalyse(vid, name):
    jobs.submit("reindex", name, video_id=vid)
    go("Library")


def open_video(vid, start=0.0):
    go("Video", open_video=vid)
    ss.play = {"video": vid, "start": float(start), "end": None, "boxes": [], "thumb": None, "label": ""}


@st.cache_resource(show_spinner=False)
def warm_clip():
    from engine.clip_model import get_clip
    return get_clip()


def ensure_clip():
    if not ready()["clip"]:
        with st.spinner("Downloading the CLIP model (about 290 MB, first run only)…"):
            warm_clip()
    else:
        with st.spinner("Loading the AI model…"):
            warm_clip()


def thumb_path(ref):
    vid, name = ref.split("/", 1)
    return library.folder(vid) / "thumbs" / name


def thumb_with_boxes(ref, boxes):
    """The moment's keyframe with its detection boxes drawn on (RGB array)."""
    img = cv2.imread(str(thumb_path(ref)))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    scale = 2 if img.shape[1] < 500 else 1
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    for i, b in enumerate(boxes or []):
        x1, y1, x2, y2 = b["box"]
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        c = BOX_COLORS[i % len(BOX_COLORS)]
        cv2.rectangle(img, p1, p2, c, 2, cv2.LINE_AA)
        text = f"{b['label']} {b['conf']:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(p1[1], th + 6)
        cv2.rectangle(img, (p1[0], ty - th - 6), (p1[0] + tw + 6, ty), c, -1)
        cv2.putText(img, text, (p1[0] + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def video_file(vid):
    meta = library.load(vid)
    return str(C.VIDEOS / meta["file"])


def chips(tags, show_colors=False):
    out = []
    for t in tags:
        if t["kind"] == "color" and not show_colors:
            continue
        label = t.get("species") or t["name"]
        n = f"{t['count']}× " if t.get("count") and t["count"] > 1 else ""
        out.append(f":{KIND_COLORS[t['kind']]}-badge[{n}{label}]")
    if out:
        st.markdown(" ".join(out))


def player(show_boxes_default=True, key="player"):
    """Video player for whatever is in ss.play, plus the keyframe with detection boxes."""
    p = ss.play
    if not p:
        st.info("Choose a result to play that moment.")
        return
    try:
        path = video_file(p["video"])
    except KeyError:
        ss.play = None
        st.info("That video is no longer in the library.")
        return
    if not Path(path).exists():
        st.error("The video file is missing from the library folder.")
        return
    end = int(np.ceil(p["end"])) if p.get("end") else None
    st.video(path, start_time=int(p["start"]), end_time=end, autoplay=True)
    span = f"{fmt_time(p['start'])} – {fmt_time(p['end'])}" if p.get("end") else f"from {fmt_time(p['start'])}"
    st.caption(f"**{span}**  {p.get('label') or ''}")
    if p.get("thumb"):
        if st.toggle("Show detection boxes", value=show_boxes_default, key=f"{key}_boxes"):
            img = thumb_with_boxes(p["thumb"], p["boxes"])
            if img is not None:
                st.image(img, caption="Keyframe of this moment with what the detectors found",
                         width="stretch")


# ------------------------------------------------------------------ indexing progress
@st.fragment(run_every=1.5)
def job_monitor():
    """Live progress of background indexing; refreshes the whole page when a job finishes."""
    active = jobs.active()
    for j in sorted(active, key=lambda j: -j["created"]):
        if j["status"] in ("queued", "running"):
            st.progress(j["progress"], text=f"**{j['name']}** · {j['message']}")
        elif j["status"] == "error":
            st.error(f"{j['name']}: {j['error']}")
        elif j["status"] == "done" and j["id"] not in ss.seen_jobs:
            ss.seen_jobs.add(j["id"])
            st.rerun(scope="app")  # show the new video everywhere
        elif j["status"] == "done":
            st.success(f"{j['name']}: added to the library", icon="✅")


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🎞️ Footage Finder")
    st.caption("Describe a moment in plain English and jump straight to it in your videos.")
    if "nav" not in ss:
        ss.nav = ss.page
    st.radio("Page", PAGES, key="nav", label_visibility="collapsed",
             on_change=lambda: ss.update(page=ss.nav))
    st.divider()
    vids = library.ids()
    st.caption(f"{len(vids)} video{'s' if len(vids) != 1 else ''} in the library")
    r = ready()
    if all(r.values()):
        st.caption("AI models: ready")
    else:
        st.caption("AI models download automatically the first time they are needed (about 300 MB).")
    if READ_ONLY:
        st.caption("Demo mode: adding and removing videos is turned off.")


# ------------------------------------------------------------------ pages
def page_search():
    st.header("Search")
    videos = library.all_videos()
    if not videos:
        st.subheader("Your library is empty")
        st.write("Add a video and it is cut into scenes, every scene is checked for animals, people, "
                 "objects and places, and then you can search it by describing what you want to see.")
        st.button("Add videos", on_click=go, args=("Library",), type="primary")
        return

    names = {v["id"]: v["name"] for v in videos}
    st.text_input("Describe a moment", key="q", placeholder="a dog running on the beach",
                  label_visibility="collapsed")
    c1, c2, c3 = st.columns(3)
    modes = ["AI search (CLIP + detectors)"] + (["Lab model (CNN + GRU, shapes)"] if lab_available() else [])
    mode = c1.selectbox("Model", modes, key="mode")
    if ss.video_filter not in names:
        ss.video_filter = ""
    video = c2.selectbox("In", [""] + list(names), key="video_filter",
                         format_func=lambda v: names.get(v, "All videos")) or None
    kind = c3.selectbox("Only moments with", ["", "animal", "person"], key="kind",
                        format_func=lambda k: KIND_LABELS[k].lower() if k else "anything") or None
    if ss.tag:
        st.button(f"Label: {ss.tag}  ✕", on_click=lambda: ss.update(tag=None), help="Remove the label filter")

    with st.expander("Or find moments that look like a picture"):
        image = st.file_uploader("Picture", type=["jpg", "jpeg", "png", "webp", "bmp"], key="image_query",
                                 label_visibility="collapsed")

    q = safe_query(ss.q)
    lab_mode = mode.startswith("Lab")
    if not (q or ss.tag or image):
        st.write("**Try**")
        cols = st.columns(4)
        for i, e in enumerate(EXAMPLES):
            cols[i % 4].button(e, key=f"ex_{i}", on_click=lambda e=e: ss.update(q=e, mode=modes[0]),
                               width="stretch")
        if lab_available():
            st.button("red circle moving left (lab model)", on_click=lambda: ss.update(
                q="red circle moving left", mode=modes[-1]))
        return

    # run the search once per distinct request; replaying a result only reruns the page
    img_bytes = image.getvalue() if image else None
    key = (q, lab_mode, video, kind, ss.tag, hashlib.sha1(img_bytes).hexdigest() if img_bytes else None,
           tuple(library.ids()))
    if ss.get("search_key") != key:
        message, concepts, spoken = "", [], []
        try:
            if img_bytes:
                img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("That file is not an image. Choose a JPG, PNG or WebP picture.")
                ensure_clip()
                results, _ = search(image=cv2.cvtColor(img, cv2.COLOR_BGR2RGB), video=video)
            elif lab_mode:
                results, unknown = search_lab(q, video)
                if unknown:
                    message = ("The lab model only knows colours, shapes and the directions left, right, "
                               "up and down. Unknown words: " + ", ".join(unknown))
            else:
                if q:
                    ensure_clip()
                results, concepts = search(q, video=video, kind=kind, tag=ss.tag)
                spoken = transcript_hits(q, video) if q else []
        except ValueError as e:
            results, message = [], str(e)
        except Exception as e:
            results, message = [], f"Search failed: {e}"
        ss.search_key = key
        ss.search_out = (results, concepts, spoken, message)
        if results:
            r0 = results[0]
            play(r0.video, r0.start, r0.end, r0.boxes, r0.thumb, r0.name)
        else:
            ss.play = None
    results, concepts, spoken, message = ss.search_out

    if message:
        st.warning(message)
    left, right = st.columns([5, 4], gap="large")
    with right:
        if img_bytes:
            title = f"Looks like {image.name}"
        elif ss.tag and not q:
            title = f"Labelled “{ss.tag}”"
        else:
            title = f"{len(results)} moment{'' if len(results) == 1 else 's'}"
        st.subheader(title)
        if concepts:
            st.caption("Looking for: " + ", ".join(
                f"**{c.count} × {c.name}**" if c.count else f"**{c.name}**" for c in concepts))
        if not results:
            st.write(f"No moment matches “{q}” with enough confidence. Try fewer words, a broader term "
                     "such as “animal”, or browse what's inside your videos.")
            st.button("What's inside", on_click=go, args=("What's inside",))
        with st.container(height=760, border=False):
            for i, r in enumerate(results):
                with st.container(border=True):
                    a, b = st.columns([2, 3])
                    tp = thumb_path(r.thumb)
                    if tp.exists():
                        a.image(str(tp), width="stretch")
                    b.markdown(f"**{fmt_time(r.start)} – {fmt_time(r.end)}** · {r.name}")
                    b.progress(min(1.0, r.score), text=f"match {r.score:.0%}")
                    b.caption(r.caption)
                    if r.reasons:
                        b.caption(" · ".join(r.reasons))
                    x, y = b.columns(2)
                    x.button("▶ Play", key=f"play_{i}", on_click=play,
                             args=(r.video, r.start, r.end, r.boxes, r.thumb, r.name), width="stretch")
                    y.button("Open video", key=f"open_{i}", on_click=open_video, args=(r.video, r.start),
                             width="stretch")
    with left:
        player(key="search_player")
        if spoken:
            st.subheader("Spoken")
            for j, h in enumerate(spoken):
                c1, c2 = st.columns([1, 5])
                c1.button(fmt_time(h["start"]), key=f"spk_{j}", on_click=play,
                          args=(h["video"], h["start"], h["end"], [], None, "subtitle"))
                c2.write(f"{h['text']}  \n:gray[{h['name']}]")


def page_library():
    st.header("Library")
    videos = sorted(library.all_videos(), key=lambda v: v.get("added", ""), reverse=True)
    c = st.columns(3)
    c[0].metric("Videos", len(videos))
    c[1].metric("Minutes of footage", f"{sum(v['duration'] for v in videos) / 60:.1f}")
    c[2].metric("Searchable moments", sum(len(v["segments"]) for v in videos))

    if not READ_ONLY:
        with st.form("upload", clear_on_submit=True, border=True):
            st.subheader("Add videos")
            st.caption(f"MP4, WebM, MOV, MKV, AVI or M4V, up to {MAX_UPLOAD_MB} MB each. Each video is cut into "
                       "scenes and analysed in the background; on a small cloud CPU expect roughly a minute "
                       "of processing per minute of HD video.")
            files = st.file_uploader("Videos", type=[e.strip(".") for e in C.VIDEO_EXTS],
                                     accept_multiple_files=True)
            subs = st.file_uploader("Subtitles, optional (used when you add one video)",
                                    type=[e.strip(".") for e in C.SUB_EXTS])
            lab = st.checkbox("Also index with the lab model (synthetic shape videos only)",
                              disabled=not lab_available())
            submitted = st.form_submit_button("Add to library", type="primary")
        if submitted:
            if not files:
                st.error("Choose a video file first.")
            else:
                for f in files:
                    tmp = Path(tempfile.mkdtemp(prefix="vs_"))
                    name = Path(f.name).name or "video.mp4"
                    path = tmp / name
                    path.write_bytes(f.getbuffer())
                    sub_path = None
                    if subs is not None and len(files) == 1:
                        sub_path = tmp / Path(subs.name).name
                        sub_path.write_bytes(subs.getbuffer())
                    jobs.submit("index", f.name, path, sub_path, cleanup_dir=tmp, lab=lab and lab_available())
                st.toast(f"Queued {len(files)} video{'s' if len(files) != 1 else ''} for analysis")
    job_monitor()

    for v in videos:
        with st.container(border=True):
            a, b, cbtn = st.columns([2, 6, 1], vertical_alignment="center")
            mid = v["segments"][len(v["segments"]) // 2]
            tp = library.folder(v["id"]) / "thumbs" / mid["thumb"]
            if tp.exists():
                a.image(str(tp), width="stretch")
            b.markdown(f"**{v['name']}**")
            facts = [fmt_time(v["duration"]), f"{len(v['shots'])} shots", f"{len(v['scenes'])} scenes",
                     f"{v['width']}×{v['height']}"] + (["subtitles"] if v.get("has_subtitles") else []) + \
                    [f"added {v.get('added', '')[:10]}"]
            b.caption(" · ".join(facts))
            labels = []
            for kind in ("animal", "person", "scene"):
                items = sorted(v.get("summary", {}).get(kind, {}).items(), key=lambda kv: -kv[1]["segments"])[:6]
                labels += [f":{KIND_COLORS[kind]}-badge[{e['species'][0] if len(e['species']) == 1 else n}]"
                           for n, e in items]
            if labels:
                b.markdown(" ".join(labels))
            cbtn.button("Open", key=f"lib_open_{v['id']}", on_click=open_video, args=(v["id"],),
                        width="stretch")


def page_video():
    videos = library.all_videos()
    if not videos:
        st.header("Video")
        st.info("The library is empty.")
        st.button("Add videos", on_click=go, args=("Library",))
        return
    names = {v["id"]: v["name"] for v in videos}
    if ss.open_video not in names:  # default: the longest video
        ss.open_video = max(videos, key=lambda v: v["duration"])["id"]
    vid = st.selectbox("Video", list(names), key="open_video", format_func=names.get)
    v = library.load(vid)
    if not ss.play or ss.play["video"] != vid:
        ss.play = {"video": vid, "start": 0.0, "end": None, "boxes": [], "thumb": None, "label": ""}

    st.header(v["name"])
    st.caption(" · ".join([fmt_time(v["duration"]), f"{len(v['shots'])} shots in {len(v['scenes'])} scenes",
                           f"{len(v['segments'])} moments", f"{v['width']}×{v['height']}, {v['fps']:.1f} fps",
                           f"analysed in {v.get('index_seconds', '?')} s"]))
    a = st.columns(5 if not READ_ONLY else 3)
    a[0].button("Search this video", on_click=go, args=("Search",), kwargs={"video_filter": vid},
                width="stretch")
    a[1].download_button("Download CSV", report_csv(v), f"{vid}-report.csv", "text/csv", width="stretch")
    a[2].download_button("Download JSON", report_json(v), f"{vid}-report.json", "application/json",
                         width="stretch")
    if not READ_ONLY:
        a[3].button("Analyse again", on_click=reanalyse, args=(vid, v["name"]), width="stretch")
        with a[4].popover("Remove", width="stretch"):
            st.write(f"Remove **{v['name']}** and its analysis from the library?")
            st.button("Yes, remove it", type="primary", on_click=remove_video, args=(vid,))

    left, right = st.columns([3, 2], gap="large")
    with left:
        player(show_boxes_default=True, key="video_player")
        # scene timeline: one coloured band per scene, white ticks at camera cuts
        d = max(v["duration"], 1e-6)
        bands = "".join(
            f'<div title="Scene {i + 1}: {sc["label"]}" style="flex:{(sc["end"] - sc["start"]) / d:.4f};'
            f'background:{SCENE_PALETTE[sc["scene"] % 8]};color:#fff;font-size:12px;padding:4px 6px;'
            f'overflow:hidden;white-space:nowrap;text-overflow:ellipsis">{sc["label"]}</div>'
            for i, sc in enumerate(v["scenes"]))
        cuts = "".join(f'<div style="position:absolute;left:{s[0] / d * 100:.3f}%;top:0;bottom:0;width:2px;'
                       f'background:#fff"></div>' for s in v["shots"][1:])
        st.markdown(f'<div style="position:relative;display:flex;border-radius:6px;overflow:hidden;'
                    f'margin:6px 0 2px">{bands}{cuts}</div>', unsafe_allow_html=True)
        st.caption("Coloured bands are scenes; white lines are camera cuts.")

        st.subheader("Moments")
        with st.container(height=620, border=False):
            for s in v["segments"]:
                with st.container(border=True):
                    c1, c2 = st.columns([2, 5])
                    tp = library.folder(vid) / "thumbs" / s["thumb"]
                    if tp.exists():
                        c1.image(str(tp), width="stretch")
                    c2.markdown(f"**{fmt_time(s['start'])} – {fmt_time(s['end'])}** · "
                                f":gray[shot {s['shot'] + 1} · scene {s.get('scene', 0) + 1}]")
                    c2.caption(s["caption"])
                    with c2:
                        chips(s["tags"], show_colors=True)
                    c2.button("▶ Play", key=f"seg_{s['i']}", on_click=play,
                              args=(vid, s["start"], s["end"], s.get("boxes", []), f"{vid}/{s['thumb']}",
                                    f"Shot {s['shot'] + 1}, scene {s.get('scene', 0) + 1}"))

    with right:
        st.subheader("What's in this video")
        summary = v.get("summary", {})
        for kind in ("animal", "person", "scene", "setting", "object"):
            items = sorted(summary.get(kind, {}).items(), key=lambda kv: -kv[1]["segments"])
            if not items:
                continue
            with st.expander(KIND_LABELS[kind], expanded=kind in ("animal", "person", "scene")):
                for name, e in items:
                    extra = []
                    if e["species"]:
                        extra.append(", ".join(e["species"]))
                    if e["max_count"] > 1:
                        extra.append(f"up to {e['max_count']} at once")
                    st.button(f"**{name}**", key=f"tag_{kind}_{name}", type="tertiary", on_click=go,
                              args=("Search",), kwargs={"tag": name, "video_filter": vid, "q": ""},
                              help="Show every moment with this label")
                    if extra:
                        st.caption("; ".join(extra))
                    ranges = {f"{fmt_time(t0)}–{fmt_time(t1)}": (t0, t1) for t0, t1 in e["times"]}
                    pk = f"t_{vid}_{kind}_{name}"
                    st.pills(name, list(ranges), key=pk, label_visibility="collapsed",
                             on_change=play_range, args=(pk, vid, ranges, name))
        if v.get("subtitles"):
            st.subheader("Subtitles")
            with st.container(height=300):
                for j, cue in enumerate(v["subtitles"][:200]):
                    c1, c2 = st.columns([1, 4])
                    c1.button(fmt_time(cue["start"]), key=f"cue_{j}", on_click=play,
                              args=(vid, cue["start"], cue["end"], [], None, "subtitle"))
                    c2.write(cue["text"])
        if not READ_ONLY:
            with st.expander(("Replace" if v.get("has_subtitles") else "Add") + " subtitles",
                             expanded=not v.get("has_subtitles")):
                f = st.file_uploader("Subtitles", type=[e.strip(".") for e in C.SUB_EXTS], key=f"subs_{vid}",
                                     label_visibility="collapsed")
                st.caption("Spoken words become searchable alongside what is seen.")
                if f is not None and st.button("Upload subtitles"):
                    from engine.media import parse_subtitles
                    with tempfile.TemporaryDirectory() as d:
                        p = Path(d) / Path(f.name).name
                        p.write_bytes(f.getbuffer())
                        library.save_subtitles(vid, parse_subtitles(p))
                    st.rerun()


def page_tags():
    st.header("What's inside your videos")
    st.caption("Everything the detectors found across the library, most frequent first. "
               "Open a label to see every moment where it appears.")
    index = tag_index()
    if not index:
        st.info("Nothing yet. Add a video to see what it contains.")
        return
    for kind, items in index.items():
        st.subheader(KIND_LABELS[kind])
        cols = st.columns(5)
        for i, (name, nv, ns, best, species) in enumerate(items[:40]):
            with cols[i % 5].container(border=True):
                tp = thumb_path(best)
                if kind != "color" and tp.exists():
                    st.image(str(tp), width="stretch")
                st.markdown(f"**{name}**")
                st.caption(f"{ns} moment{'' if ns == 1 else 's'} in {nv} video{'' if nv == 1 else 's'}"
                           + (f"  \n{', '.join(species[:3])}{', …' if len(species) > 3 else ''}" if species else ""))
                st.button("Show moments", key=f"browse_{kind}_{name}", on_click=go, args=("Search",),
                          kwargs={"tag": name, "q": "", "video_filter": ""}, width="stretch")


{"Search": page_search, "Library": page_library, "Video": page_video, "What's inside": page_tags}[ss.page]()
