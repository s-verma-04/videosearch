"""Paths, model files and tuning constants in one place.
Most values can be overridden with environment variables (VS_*)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("VS_DATA", ROOT / "data"))
VIDEOS = DATA / "videos"          # playable copies of every indexed video
LIBRARY = DATA / "library"        # one folder of analysis results per video
MODELS = Path(os.environ.get("VS_MODELS", ROOT / "models"))

ASSETS = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
WEIGHTS = {
    # CLIP ViT-B/32 trained on DataComp-1B, TorchScript export (image + text encoders)
    "clip": os.environ.get("VS_CLIP", "clip_b32_datacomp.ts"),
    # YOLO11 object detector trained on COCO (80 classes, 10 of them animals)
    "detector": os.environ.get("VS_DETECTOR", "yolo11n.pt"),
    # YOLO11 image classifier trained on ImageNet-1k (398 animal species)
    "classifier": os.environ.get("VS_CLASSIFIER", "yolo11n-cls.pt"),
}

VIDEO_EXTS = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v")
SUB_EXTS = (".srt", ".vtt")

# Scene-cut detection
CUT_SAMPLE_FPS = 8.0        # frames per second compared for cuts
CUT_THRESHOLD = 0.35        # histogram distance that always counts as a cut
CUT_ADAPTIVE_K = 5.0        # or: distance > mean + k * std of recent distances
MIN_SHOT_SECONDS = 1.0
MAX_SEGMENT_SECONDS = 5.0   # long shots are split into searchable moments of this length
KEYFRAMES_PER_SEGMENT = 3

# Detection and tagging
DET_CONF = float(os.environ.get("VS_DET_CONF", 0.45))   # people and animals
OBJECT_CONF = 0.55          # other objects
SPECIES_CONF = 0.30         # ImageNet classifier confidence for a species name
ANIMAL_ONLY_CONF = 0.80     # classifier confidence to report an animal the detector missed ...
ANIMAL_HINT_CONF = 0.20     # ... or a lower confidence when CLIP agrees
SCENE_CONF = 0.35           # CLIP zero-shot probability for a scene label
LAB_SEGMENT_SECONDS = 2.0   # fixed windows used by the lab (CNN+GRU) model
