"""L1 benchmark: one variant, one repetition (Benchmarking p.29-30).

    python bench/run.py --config bench/configs/vm-dev.yaml --variant yolov8n-coco-640-fp32-onnx --rep 0
    python bench/run.py --config bench/configs/pi5-cpu.yaml --idle     # idle power/system baseline
    python bench/run.py --config bench/configs/pi5-cpu.yaml --variant <v> --duration-s 1800   # stability (R8)
    python bench/run.py --config bench/configs/pi5-cpu.yaml --variant <v> --rate 2            # paced: power at the robot's rate

Timer (L1 "pipeline latency" without the camera, p.9): frame already decoded in RAM ->
detections in frame pixels. Frames are replayed from a fixed list, the same on every device.
Single stream, batch 1, no overlap: throughput = 1 / latency. With --rate, the steady state is paced
(one frame per tick, like a camera at that rate, p.36): what the robot draws when the detector is capped (R1).

Writes results/raw/<device>/<variant>/<utc>-rep<k>/ (or <utc>-stability/): frames.csv (every frame, warm-up
flagged), system.csv (monitor), meta.json (versions, config, manifest entry, commit).
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import pandas as pd
import yaml

from edgetrash import load_variant
from edgetrash.detector import read_manifest
from meta import RAW, REPO, run_meta
from monitor import Monitor


def load_config(path: Path) -> dict:
    """bench/protocol.yaml (shared by every device) + the device config, which wins where both set a value."""
    return yaml.safe_load((REPO / "bench/protocol.yaml").read_text()) | yaml.safe_load(Path(path).read_text())


def load_frames(cfg: dict) -> list:
    lst = REPO / cfg["frames"]
    if not lst.exists():
        raise SystemExit(f"{lst} missing: on the VM run bash setup/setup.sh --config vm-dev (writes the COCO splits)")
    paths = [REPO / p.strip() for p in lst.read_text().splitlines() if p.strip()][: cfg["n_frames"]]
    frames = [cv2.imread(str(p)) for p in paths]
    if missing := [p for p, f in zip(paths, frames, strict=True) if f is None]:
        raise SystemExit(
            f"{len(missing)}/{len(paths)} frames unreadable, e.g. {missing[0]}: "
            "on the VM say yes to the COCO download (setup.sh --config vm-dev), on a Pi re-run the bundle's install.sh"
        )
    return frames


def out_dir(device: str, name: str, suffix: str = "") -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    d = RAW / device / name / f"{stamp}{suffix}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_idle(cfg: dict) -> Path:
    """>= 60 s with nothing running: P_idle for the energy formula (p.30)."""
    mon = Monitor(cfg["sample_period_s"])
    t0 = time.time()
    mon.start()
    time.sleep(cfg["idle_s"])
    rows = mon.stop()
    d = out_dir(cfg["device"], "idle")
    pd.DataFrame(rows).to_csv(d / "system.csv", index=False)
    meta = {"kind": "idle", "t_start": t0, "t_end": time.time(), "config": cfg, "meta": run_meta()}
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    return d


def measure(det, frames: list, cfg: dict, rate: float | None) -> tuple[list[dict], float | None]:
    """The timed loop. Returns one row per frame and the unix time the steady state started."""
    warmup, duration, min_frames = cfg["warmup_frames"], cfg["duration_s"], cfg["min_frames"]
    rows, i = [], 0
    t_steady = time.time() if warmup == 0 else None
    next_tick = time.perf_counter()
    while True:
        if rate and i >= warmup:  # warm-up runs flat-out, the steady state is paced
            time.sleep(max(0.0, next_tick - time.perf_counter()))
            next_tick = max(next_tick, time.perf_counter()) + 1 / rate  # a slow frame doesn't build up a backlog
        frame_idx = i % len(frames)
        t_unix = time.time()
        dets, t = det(frames[frame_idx])
        rows.append(
            {
                "i": i,
                "frame": frame_idx,
                "t_unix": t_unix,
                "warmup": i < warmup,
                **t,
                "total_ms": t["pre_ms"] + t["infer_ms"] + t["post_ms"],
                "n_dets": len(dets),
            }
        )
        i += 1
        if i == warmup:
            t_steady = time.time()
        if t_steady and time.time() - t_steady >= duration and i - warmup >= min_frames:
            return rows, t_steady


def run_variant(cfg: dict, variant: str, rep: int | None, kind: str = "run", rate: float | None = None) -> Path:
    frames = load_frames(cfg)
    t_load = time.perf_counter()
    det = load_variant(variant, conf=cfg["conf"], iou=cfg["iou"])
    load_s = time.perf_counter() - t_load  # cold start: model file -> ready (p.7)

    mon = Monitor(cfg["sample_period_s"], extra=getattr(det.backend, "telemetry", None))  # OAK: the camera's own sensors
    mon.start()
    rows, t_steady = measure(det, frames, cfg, rate)
    t_end = time.time()
    sys_rows = mon.stop()
    warmup = cfg["warmup_frames"]

    if kind != "run":
        suffix = f"-{kind}"
    elif rep is not None:
        suffix = f"-rep{rep}"
    else:
        suffix = ""
    if rate:
        suffix += f"-{rate:g}hz"
    d = out_dir(cfg["device"], variant, suffix)
    pd.DataFrame(rows).to_csv(d / "frames.csv", index=False)
    pd.DataFrame(sys_rows).to_csv(d / "system.csv", index=False)
    meta = {
        "kind": kind,
        "variant": variant,
        "rep": rep,
        "rate_hz": rate,
        "load_s": load_s,
        "t_steady": t_steady,
        "t_end": t_end,
        "steady_frames": len(rows) - warmup,
        "backend": det.backend.info(),
        "manifest": read_manifest()[variant],
        "config": cfg,
        "meta": run_meta(),
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    steady = pd.DataFrame(rows[warmup:])["total_ms"]
    label = f"rep {rep}" if kind == "run" else kind
    print(
        f"{variant} {label}: p50 {steady.quantile(0.5):.1f} ms  p95 {steady.quantile(0.95):.1f} ms  "
        f"({len(steady)} frames) -> {d.relative_to(REPO)}"
    )
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--variant")
    ap.add_argument("--rep", type=int)
    ap.add_argument("--idle", action="store_true")
    ap.add_argument("--duration-s", type=float, help="stability run (R8): this many seconds of steady state, kept out of the rep medians")
    ap.add_argument("--rate", type=float, help="pace the steady state at this many frames per second (default: flat-out)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.duration_s:
        cfg["duration_s"] = args.duration_s
    governor = run_meta()["governor"]
    if cfg.get("governor") and governor not in (None, cfg["governor"]):
        print(f"WARNING: CPU governor is {governor}, protocol says {cfg['governor']}: run setup/setup.sh")
    if args.idle:
        print(f"idle -> {run_idle(cfg).relative_to(REPO)}")
    elif args.variant:
        run_variant(cfg, args.variant, args.rep, "stability" if args.duration_s else "run", args.rate)
    else:
        ap.error("give --variant or --idle")


if __name__ == "__main__":
    main()
