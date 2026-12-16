"""Live benchmark on the OAK-D Pro alone (issue #62): the camera captures, the VPU runs our .blob, the host only decodes.

    python bench/live_oak.py --config bench/configs/oak.yaml --fps 10 15 20   # idle + every OAK variant x camera rate x reps
    python bench/live_oak.py --config bench/configs/oak.yaml --variant yolov8n-coco-640-fp16-oak --reps 1 --no-idle

Unlike run.py (replayed frames uploaded over USB, one in flight), nothing goes host -> camera: this is the
robot config "detector on the OAK". Workload = the robot's: RGB + stereo 640x400 aligned to the RGB, the network
on the RGB output (resized and letterboxed by the camera), and on the host the 3D distance of the best detection
from the depth frame. Same frames for every variant only in the sense of the same scene: point the camera at a
fixed scene and keep it still (live frames, not a fixed list: say so next to the results).

Timers, per inference (no pre-processing on the host):
- infer_ms = capture -> raw tensors on the host (ISP, resize, NN, USB), from the frame's capture timestamp (dai.Clock)
- post_ms  = host decode + NMS + 3D lookup (the same edgetrash post-processing as every other device)
The camera's input queue holds 1 frame: the network always takes the newest one, so latency never includes frames
waiting in a queue (docs/problems.md, 2026-12-16).

The camera rate is a variable, not a setting: at 30 fps the camera's own work (ISP, stereo) doubles the LEON load and
the network gets slower than at 15 fps (one-off check, 2026-12-16). --fps takes several rates; each run records its
rate as rate_hz, the field analyze.py already uses for paced runs: one summary.csv row per variant x rate, and
results/figures/rate_oak-live.png (latency and fps against the camera rate, one line per variant).

Writes results/raw/oak-live/<variant>/<utc>-rep<k>/ in run.py's format: frames.csv, system.csv (host monitor + the
camera's own oak_* sensors), meta.json. analyze.py then puts device "oak-live" in results/summary.csv, oak_* columns
included, next to the replayed "oak" runs.
"""

import argparse
import json
import random
import time
from collections import deque
from datetime import timedelta
from pathlib import Path

import depthai as dai
import numpy as np
import pandas as pd

from edgetrash.backends.oak_telemetry import snapshot
from edgetrash.detector import MODEL_DIR, Detector, read_manifest, sha256
from meta import REPO, run_meta
from monitor import Monitor
from run import load_config, out_dir

DEVICE = "oak-live"
DEPTH_RANGE_MM = (100, 5000)  # same thresholds as tools/oak/oak_spatial.py
BOX_SCALE = 0.5  # depth from the central half of the box, so the floor around the can doesn't count
MAX_DEPTH_GAP_MS = 50  # a depth frame further than this from the NN frame is not used


def telemetry(device: dai.Device):
    return lambda: {f"oak_{k}": v for k, v in snapshot(device).items()}


def check_model(variant: str) -> tuple[dict, Path]:
    v = read_manifest()[variant]
    if v.get("backend") != "oak":
        raise SystemExit(f"{variant} is not an OAK variant (backend: {v.get('backend')})")
    path = MODEL_DIR / v["file"]
    if not path.exists():
        raise SystemExit(f"{path} missing: bash models/fetch.sh {v['file']}" + (f" {v['anchors']}" if v.get("anchors") else ""))
    if v.get("sha256") and sha256(path) != v["sha256"]:
        raise SystemExit(f"{path} checksum differs from the manifest: wrong or corrupted file")
    return v, path


def build(pipeline: dai.Pipeline, blob: Path, size: int, fps: float):
    """The robot's workload. Returns the NN output queue and the depth queue."""
    rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A, sensorFps=fps)
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B, sensorFps=fps)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C, sensorFps=fps)
    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    # aligned depth takes the RGB sensor's width (1352 on our OAK), but must be a multiple of 16: 4:3 like the sensor
    stereo.setOutputSize(640, 480)
    left.requestOutput((640, 400), fps=fps).link(stereo.left)
    right.requestOutput((640, 400), fps=fps).link(stereo.right)
    nn = pipeline.create(dai.node.NeuralNetwork)
    nn.setBlobPath(str(blob))
    # the .blob takes uint8 planar RGB, letterboxed like edgetrash.preprocess (the camera pads in black, not grey 114)
    rgb.requestOutput((size, size), type=dai.ImgFrame.Type.RGB888p, resizeMode=dai.ImgResizeMode.LETTERBOX, fps=fps).link(nn.input)
    nn.input.setBlocking(False)
    nn.input.setMaxSize(1)  # always the newest frame
    return nn.out.createOutputQueue(maxSize=4, blocking=False), stereo.depth.createOutputQueue(maxSize=8, blocking=False)


def best_depth_mm(dets, msg: dai.NNData, depths: deque) -> tuple[float | None, float | None]:
    """Median depth inside the central part of the most confident box, in the depth frame closest in time."""
    if not dets or not depths:
        return None, None
    ts = msg.getTimestamp()
    frame = min(depths, key=lambda d: abs(d.getTimestamp() - ts))
    gap_ms = abs((frame.getTimestamp() - ts).total_seconds()) * 1e3
    nn_tr, d_tr = msg.getTransformation(), frame.getTransformation()
    if gap_ms > MAX_DEPTH_GAP_MS or nn_tr is None or not nn_tr.isValid() or not d_tr.isValid():
        return None, gap_ms
    x0, y0, x1, y1 = max(dets, key=lambda d: d.score).box  # network-input pixels (no un-letterbox)
    rect = dai.RotatedRect(dai.Point2f((x0 + x1) / 2, (y0 + y1) / 2), dai.Size2f((x1 - x0) * BOX_SCALE, (y1 - y0) * BOX_SCALE), 0)
    rx0, ry0, rx1, ry1 = (int(round(v)) for v in nn_tr.remapRectTo(d_tr, rect).getOuterRect())
    depth = frame.getFrame()
    roi = depth[max(ry0, 0) : max(ry1, 0) + 1, max(rx0, 0) : max(rx1, 0) + 1]
    roi = roi[(roi > DEPTH_RANGE_MM[0]) & (roi < DEPTH_RANGE_MM[1])]
    return (float(np.median(roi)) if roi.size else None), gap_ms


def run_idle(cfg: dict) -> Path:
    """Camera booted, no pipeline: the oak_* baseline (temperature, memory) for this session."""
    with dai.Device() as device:
        device.setMaxReconnectionAttempts(0)  # a device error stops the run instead of looping
        mon = Monitor(cfg["sample_period_s"], extra=telemetry(device))
        t0 = time.time()
        mon.start()
        time.sleep(cfg["idle_s"])
        rows = mon.stop()
    d = out_dir(DEVICE, "idle")
    pd.DataFrame(rows).to_csv(d / "system.csv", index=False)
    meta = {"kind": "idle", "t_start": t0, "t_end": time.time(), "config": cfg, "meta": run_meta()}
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return d


def run_live(cfg: dict, variant: str, rep: int | None, fps: float) -> Path:
    v, blob = check_model(variant)
    size = v["input_size"]
    head_opts = {"normalized": v.get("normalized_boxes", False)}
    if v.get("anchors"):
        head_opts["anchors"] = np.load(MODEL_DIR / v["anchors"])
    det = Detector(None, v["head"], size, cfg["conf"], cfg["iou"], **head_opts)  # post-processing only
    warmup, duration, min_frames = cfg["warmup_frames"], cfg["duration_s"], cfg["min_frames"]

    t_load = time.perf_counter()
    with dai.Device() as device:
        device.setMaxReconnectionAttempts(0)  # a device error stops the run instead of looping
        backend = {
            "runtime": "depthai",
            "version": dai.__version__,
            "mode": "live",
            "shaves": v.get("backend_opts", {}).get("shaves"),
            "cam_fps": fps,
            "nn_queue": 1,
            "device_id": device.getDeviceInfo().getDeviceId(),
            "usb": device.getUsbSpeed().name,
        }
        with dai.Pipeline(device) as pipeline:
            q_nn, q_depth = build(pipeline, blob, size, fps)
            pipeline.start()
            first = q_nn.get(timedelta(seconds=30))  # cold start: device boot + blob upload + first inference (p.7)
            if first is None:
                raise SystemExit(f"{variant}: no network output in 30 s, see the device errors above")
            load_s = time.perf_counter() - t_load
            del first
            mon = Monitor(cfg["sample_period_s"], extra=telemetry(device))
            mon.start()
            depths: deque = deque(maxlen=8)
            rows, i, t_steady = [], 0, time.time() if warmup == 0 else None
            while True:
                depths.extend(q_depth.tryGetAll())
                msg = q_nn.tryGet()
                if msg is None:
                    if not pipeline.isRunning():
                        raise SystemExit(f"{variant}: pipeline stopped, see the device errors above")
                    time.sleep(0.001)
                    continue
                t_unix = time.time()
                infer_ms = (dai.Clock.now() - msg.getTimestamp()).total_seconds() * 1e3
                t0 = time.perf_counter()
                raw = [np.asarray(msg.getTensor(n, dequantize=True), dtype=np.float32) for n in msg.getAllLayerNames()]
                dets = det.postprocess(raw, None, (size, size))
                z_mm, gap_ms = best_depth_mm(dets, msg, depths)
                post_ms = (time.perf_counter() - t0) * 1e3
                rows.append(
                    {
                        "i": i,
                        "frame": msg.getSequenceNum(),
                        "t_unix": t_unix,
                        "warmup": i < warmup,
                        "pre_ms": 0.0,
                        "infer_ms": infer_ms,
                        "post_ms": post_ms,
                        "total_ms": infer_ms + post_ms,
                        "n_dets": len(dets),
                        "z_mm": z_mm,
                        "depth_gap_ms": gap_ms,
                    }
                )
                i += 1
                if i == warmup:
                    t_steady = time.time()
                if t_steady and time.time() - t_steady >= duration and i - warmup >= min_frames:
                    break
            t_end = time.time()
            sys_rows = mon.stop()

    d = out_dir(DEVICE, variant, (f"-rep{rep}" if rep is not None else "") + f"-{fps:g}hz")
    pd.DataFrame(rows).to_csv(d / "frames.csv", index=False)
    pd.DataFrame(sys_rows).to_csv(d / "system.csv", index=False)
    meta = {
        "kind": "run",
        "variant": variant,
        "rep": rep,
        "rate_hz": fps,  # the camera's rate: analyze.py keeps each rate apart
        "load_s": load_s,
        "t_steady": t_steady,
        "t_end": t_end,
        "steady_frames": len(rows) - warmup,
        "backend": backend,
        "manifest": v,
        "config": cfg,
        "meta": run_meta(),
    }
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    steady = pd.DataFrame(rows[warmup:])
    sys_df = pd.DataFrame(sys_rows)
    temp = sys_df["oak_temp_avg_c"].max() if "oak_temp_avg_c" in sys_df else float("nan")
    print(
        f"{variant} @ {fps:g} fps rep {rep}: p50 {steady.total_ms.quantile(0.5):.1f} ms  p95 {steady.total_ms.quantile(0.95):.1f} ms  "
        f"{len(steady) / (t_end - t_steady):.1f} fps  OAK max {temp:.1f} °C  ({len(steady)} frames) -> {d.relative_to(REPO)}"
    )
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="bench/configs/oak.yaml: its OAK variants")
    ap.add_argument("--variant", help="only this variant (default: every OAK variant of the config)")
    ap.add_argument("--reps", type=int, help="override the protocol's reps")
    ap.add_argument("--fps", type=float, nargs="+", default=[15.0], help="camera rate(s), e.g. 10 15 20 (default 15)")
    ap.add_argument("--cooldown-s", type=float, help="pause between runs (default: protocol's cooldown_s)")
    ap.add_argument("--no-idle", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config) | {"device": DEVICE, "frames": "live camera"}
    cooldown = args.cooldown_s if args.cooldown_s is not None else cfg["cooldown_s"]
    variants = [args.variant] if args.variant else [x for x in cfg["variants"] if read_manifest().get(x, {}).get("backend") == "oak"]
    if not args.no_idle:
        print(f"idle -> {run_idle(cfg).relative_to(REPO)}")
    combos = [(v, f) for v in variants for f in args.fps]
    for rep in range(args.reps or cfg["reps"]):
        order = combos[:]
        random.Random(rep).shuffle(order)  # interleaved, like sweep.py: drift (heat, scene) spreads over every cell
        for v, f in order:
            time.sleep(cooldown)
            run_live(cfg, v, rep, f)
    print("then: python bench/analyze.py  (device oak-live in results/summary.csv)")


if __name__ == "__main__":
    main()
