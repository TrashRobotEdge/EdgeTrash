"""
Test thermique de l'OAK-D Pro, sur le modèle du test du Pi 4 (docs/hardware/pi4-logs/RESULTS.md).

Trois phases, une ligne de CSV par seconde :
  1. idle     : caméra démarrée, aucun pipeline                  (défaut 120 s)
  2. load     : charge du robot = caméra couleur + stéréo 640x400
                + SpatialDetectionNetwork (yolov6-nano, 7 SHAVE)  (défaut 600 s)
  3. cooldown : pipeline arrêté                                  (défaut 60 s)

Colonnes : t_unix, phase, t_phase_s, la télémétrie de tools/oak/telemetry.py (températures,
charge des LEON, DDR, CMX, tas), puis fps et latence du réseau (p50 / max, en ms, de la capture
à la réception sur l'hôte, USB compris), et l'état du projecteur IR.
La fréquence d'horloge n'est pas exposée : si la puce ralentissait, on le verrait aux fps et à la latence.

Lancement : python tools/oak/oak_thermal.py [--idle 120] [--load 600] [--cooldown 60] [--ir]
                                            [--model x.rvc2.tar.xz] [--shaves 7] [--out chemin.csv]
                                            [--fps 15] [--nn-queue 1]
Pas d'écran nécessaire (marche en ssh sur le Pi). Ctrl+C arrête proprement, le CSV est gardé.
Premier lancement : yolov6-nano est téléchargé depuis le Luxonis Hub (internet requis).
"""

import argparse
import csv
import statistics
import time
from datetime import datetime
from pathlib import Path

import depthai as dai
from telemetry import FIELDS, snapshot

LOGS = Path(__file__).resolve().parents[2] / "docs" / "hardware" / "oak-logs"

parser = argparse.ArgumentParser()
parser.add_argument("--idle", type=float, default=120, help="durée de la phase repos (s)")
parser.add_argument("--load", type=float, default=600, help="durée de la phase charge (s)")
parser.add_argument("--cooldown", type=float, default=60, help="durée de la phase refroidissement (s)")
parser.add_argument("--period", type=float, default=1.0, help="une ligne toutes les N s (défaut 1)")
parser.add_argument("--ir", action="store_true", help="projecteur de points IR allumé pendant la charge (chauffe plus)")
parser.add_argument("--model", help="NN Archive RVC2 locale (défaut : yolov6-nano du Hub)")
parser.add_argument("--shaves", type=int, default=7, help="SHAVE du réseau (7 max avec la stéréo)")
parser.add_argument("--fps", type=float, help="cadence des caméras (défaut DepthAI, ~30). Sous la cadence du réseau : moins d'attente")
parser.add_argument("--nn-queue", type=int, help="taille de la file d'entrée du réseau (1 = toujours l'image la plus récente)")
parser.add_argument("--out", type=Path, default=LOGS / f"oak-thermal-{datetime.now():%Y%m%dT%H%M%S}.csv")
args = parser.parse_args()

COLUMNS = ["t_unix", "phase", "t_phase_s", *FIELDS, "fps", "nn_latency_p50_ms", "nn_latency_max_ms", "ir", "cam_fps", "nn_queue"]
SETTINGS = {"cam_fps": args.fps or "default", "nn_queue": args.nn_queue or "default"}  # réglages du run, sur chaque ligne
summary: dict[str, list[dict]] = {}


def build_workload(pipeline: dai.Pipeline) -> dai.MessageQueue:
    """La charge du robot (même pipeline que oak_spatial.py), sans affichage."""
    if args.model:
        archive = dai.NNArchive(args.model)
    else:
        archive = dai.NNArchive(dai.getModelFromZoo(dai.NNModelDescription("yolov6-nano", platform="RVC2")))
    cam_rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
    left.requestOutput((640, 400), fps=args.fps).link(stereo.left)
    right.requestOutput((640, 400), fps=args.fps).link(stereo.right)
    nn = pipeline.create(dai.node.SpatialDetectionNetwork).build(cam_rgb, stereo, archive, fps=args.fps)
    if archive.getModelType() == dai.ModelType.SUPERBLOB:
        nn.setNNArchive(archive, args.shaves)
    nn.input.setBlocking(False)
    if args.nn_queue:
        nn.input.setMaxSize(args.nn_queue)
    return nn.out.createOutputQueue(maxSize=8, blocking=False)


def run_phase(name: str, duration: float, device: dai.Device, writer: csv.DictWriter, f, queue=None, ir=False) -> None:
    """Échantillonne la télémétrie toutes les `period` s ; vide la file du réseau entre deux lignes."""
    print(f"\n== {name} : {duration:.0f} s")
    rows = summary.setdefault(name, [])
    start = next_sample = time.time()
    frames, latencies = 0, []
    while time.time() - start < duration:
        if queue is not None:
            for msg in queue.tryGetAll():
                frames += 1
                latencies.append((dai.Clock.now() - msg.getTimestamp()).total_seconds() * 1000)
        now = time.time()
        if now < next_sample:
            time.sleep(0.005)
            continue
        row = {"t_unix": round(now, 3), "phase": name, "t_phase_s": round(now - start, 1), **snapshot(device), "ir": int(ir), **SETTINGS}
        if queue is not None:
            row["fps"] = round(frames / args.period, 2)
            if latencies:
                row["nn_latency_p50_ms"] = round(statistics.median(latencies), 2)
                row["nn_latency_max_ms"] = round(max(latencies), 2)
        writer.writerow(row)
        f.flush()  # rien de perdu si la caméra s'éteint (105 °C) ou si on coupe
        rows.append(row)
        print(
            f"\r[{name} {row['t_phase_s']:6.0f} s] {row['temp_avg_c']:5.1f} °C (upa {row['temp_upa_c']:5.1f})  "
            f"CSS {row['cpu_css_pct']:5.1f} %  DDR {row['ddr_used_mib']:6.1f} MiB  "
            f"{row.get('fps', ''):>6} fps  p50 {row.get('nn_latency_p50_ms', ''):>7} ms",
            end="",
            flush=True,
        )
        frames, latencies = 0, []
        next_sample += args.period


def print_summary() -> None:
    print("\n\n== Résumé par phase")
    print(f"{'phase':9} {'temp min/max/moy (°C)':>24} {'CPU CSS moy':>12} {'DDR max (MiB)':>14} {'fps moy':>8} {'p50 moy (ms)':>13}")
    for name, rows in summary.items():
        if not rows:
            continue
        temps = [r["temp_avg_c"] for r in rows]
        fps = [r["fps"] for r in rows if "fps" in r]
        p50 = [r["nn_latency_p50_ms"] for r in rows if "nn_latency_p50_ms" in r]
        print(
            f"{name:9} {min(temps):7.1f} / {max(temps):5.1f} / {statistics.mean(temps):5.1f}"
            f" {statistics.mean(r['cpu_css_pct'] for r in rows):11.1f} %"
            f" {max(r['ddr_used_mib'] for r in rows):14.1f}"
            f" {statistics.mean(fps) if fps else float('nan'):8.1f}"
            f" {statistics.mean(p50) if p50 else float('nan'):13.1f}"
        )


args.out.parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=COLUMNS)
    writer.writeheader()
    device = dai.Device()
    if args.period < 1:
        device.setSystemInformationLoggingRate(1 / args.period)  # le firmware publie à 1 Hz par défaut
    try:
        print(f"OAK {device.getDeviceInfo().getDeviceId()}, USB {device.getUsbSpeed().name}, DepthAI {dai.__version__}, {SETTINGS}")
        run_phase("idle", args.idle, device, writer, f)

        pipeline = dai.Pipeline(device)
        queue = build_workload(pipeline)
        pipeline.start()
        if args.ir:
            device.setIrLaserDotProjectorIntensity(1.0)
        run_phase("load", args.load, device, writer, f, queue=queue, ir=args.ir)
        if args.ir:
            device.setIrLaserDotProjectorIntensity(0.0)
        pipeline.stop()

        if device.isClosed():  # selon la version, arrêter le pipeline peut fermer la caméra
            device = dai.Device()
        run_phase("cooldown", args.cooldown, device, writer, f)
    except KeyboardInterrupt:
        print("\nArrêt demandé.")
    finally:
        print_summary()
        if not device.isClosed():
            device.close()
        print(f"\nCSV : {args.out}")
