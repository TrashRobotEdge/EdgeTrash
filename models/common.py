"""Helpers shared by the model scripts: manifest entries and calibration images."""

import importlib.metadata
import os
import platform
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import yaml

from edgetrash.detector import MANIFEST, MODEL_DIR, sha256
from edgetrash.preprocess import letterbox, to_tensor

REPO = MANIFEST.parent.parent
# Ultralytics installs missing packages on the fly, unpinned. Off: a missing package must fail loudly.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


ULTRALYTICS = {"yolov5nu", "yolov8n", "yolo11n"}  # archs trained and exported by Ultralytics
CALIB_LIMIT = 200  # calibration images; keeps export and compile to a few minutes


def tag_of(weights: str) -> str:
    """Weights tag used in variant names: "coco", or the file name after the arch (yolov8n-cans.pt -> cans)."""
    return "coco" if weights == "coco" else Path(weights).stem.split("-", 1)[-1]


def inherited(entry: dict) -> dict:
    """The manifest fields a compiled variant takes over from the variant it was compiled from."""
    keys = ("arch", "weights", "input_size", "head", "classes", "anchors")
    return {k: entry[k] for k in keys if k in entry}


def versions(*packages: str) -> dict:
    out = {"python": platform.python_version()}
    for p in packages:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def relative_argv() -> list[str]:
    """The command line with repo paths made relative: same string on every machine."""
    return [str(Path(a).relative_to(REPO)) if Path(a).is_absolute() and Path(a).is_relative_to(REPO) else a for a in sys.argv]


def register(name: str, file: Path | None, packages: tuple[str, ...] = (), **entry) -> None:
    """Add or replace one variant in models/manifest.yaml. Records the command that made it."""
    data = yaml.safe_load(MANIFEST.read_text()) if MANIFEST.exists() else {}
    data = data or {}
    variants = data.setdefault("variants", {})
    if file is not None:
        entry = {"file": file.name, "sha256": sha256(file), "size_mb": round(file.stat().st_size / 1e6, 2), **entry}
    entry["made_by"] = "python " + shlex.join(relative_argv())
    entry["versions"] = versions(*packages)
    # Compare without the date: same file, same command, same tools -> keep the old entry (and its date).
    old = {k: v for k, v in variants.get(name, {}).items() if k != "made_at"}
    if old == entry:
        print(f"[manifest] {name} unchanged")
        return
    made_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    new = {k: v for k, v in entry.items() if k != "versions"}
    # versions goes last only so the YAML reads well
    variants[name] = {**new, "made_at": made_at, "versions": entry["versions"]}
    MANIFEST.write_text(yaml.safe_dump(data, sort_keys=False))
    print(f"[manifest] {name}")


def model_path(name: str, ext: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return MODEL_DIR / f"{name}.{ext}"


def pretrained(arch: str) -> Path:
    """Where Ultralytics downloads the COCO weights: models/files/ (never git)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return MODEL_DIR / f"{arch}.pt"


def read_list(list_file: Path) -> list[Path]:
    """A split file: one image path per line, relative to the repo root."""
    return [REPO / line.strip() for line in Path(list_file).read_text().splitlines() if line.strip()]


def calib_tensors(list_file: Path, size: int, layout: str = "nchw", dtype: str = "float32", limit: int | None = None):
    """Calibration inputs with exactly our preprocessing (Benchmarking p.13: calibration set disjoint from test)."""
    for path in read_list(list_file)[:limit]:
        rgb, _ = letterbox(cv2.imread(str(path)), size)
        yield to_tensor(rgb, layout, dtype)
