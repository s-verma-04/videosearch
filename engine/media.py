"""Video file helpers (FFmpeg comes with the imageio-ffmpeg package) and subtitle parsing."""
import re
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg

BROWSER_CODECS = {"h264", "vp8", "vp9", "av1"}


def ffmpeg():
    return imageio_ffmpeg.get_ffmpeg_exe()


def video_codec(path):
    """Codec name of the first video stream, read from FFmpeg's banner (no ffprobe needed)."""
    r = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                       errors="ignore")
    m = re.search(r"Stream #\S+.*?: Video: (\w+)", r.stderr)
    return m.group(1).lower() if m else None


def needs_transcode(path):
    path = Path(path)
    return path.suffix.lower() not in (".mp4", ".m4v", ".webm") or video_codec(path) not in BROWSER_CODECS


def make_playable(src, dst, progress=None):
    """Copy src to dst, converting to H.264/AAC MP4 when a browser could not play it."""
    src, dst = Path(src), Path(dst)
    if not needs_transcode(src):
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        return dst
    dst = dst.with_suffix(".mp4")
    cmd = [ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:a", "aac", "-b:a", "128k",
           "-movflags", "+faststart", str(dst)]
    if progress:
        progress(0.0, "Converting video for the browser")
    subprocess.run(cmd, check=True, capture_output=True)
    return dst


# ---------------------------------------------------------------- subtitles
STAMP = r"(?:(\d+):)?(\d+):(\d+)[,.](\d+)"


def _sec(h, m, s, ms):
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + float("0." + ms)


def parse_subtitles(path):
    """Read an .srt or .vtt file into [{start, end, text}]."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="ignore").replace("\r\n", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        m = re.search(STAMP + r"\s*-->\s*" + STAMP + r"[^\n]*\n(.+)", block, re.S)
        if m:
            g = m.groups()
            body = re.sub(r"<[^>]+>", "", g[8])  # strip <i>, <b>, VTT voice tags
            body = " ".join(body.split())
            if body:
                cues.append({"start": _sec(*g[0:4]), "end": _sec(*g[4:8]), "text": body})
    return cues
