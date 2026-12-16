"""
Fiche d'identité de l'OAK-D Pro, l'équivalent de docs/hardware/Commands.md pour la caméra.

Écrit tout ce que DepthAI sait de la caméra branchée (modèle, révision, USB, capteurs, IMU,
calibration, champ de vision, écart stéréo) puis 10 lectures de télémétrie au repos
(température, charge CPU, RAM), dans docs/hardware/oak-logs/oak-facts.txt.
Pas besoin d'écran. Les PC/Pi Linux ajoutent `lsusb -t` (la caméra doit être à 5000M).

Lancement : python tools/oak/oak_facts.py [--out chemin.txt] [--samples 10]
"""

import argparse
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import depthai as dai
from telemetry import describe, snapshot

parser = argparse.ArgumentParser()
parser.add_argument(
    "--out",
    type=Path,
    default=Path(__file__).resolve().parents[2] / "docs" / "hardware" / "oak-logs" / "oak-facts.txt",
)
parser.add_argument("--samples", type=int, default=10, help="lectures de télémétrie au repos (1 par seconde)")
args = parser.parse_args()

lines = []


def section(title: str, *rows) -> None:
    lines.append(f"\n== {title}")
    lines.extend(str(r) for r in rows)


def safe(fn, default="indisponible"):
    try:
        return fn()
    except Exception as e:  # une info manquante ne doit pas empêcher d'écrire le reste
        return f"{default} ({type(e).__name__}: {e})"


section("DATE", datetime.now().isoformat(timespec="seconds"))
section("HOTE", f"{platform.node()} {platform.system()} {platform.release()} {platform.machine()}", f"Python {sys.version.split()[0]}")
section("DEPTHAI", dai.__version__)

with dai.Device() as device:
    info = device.getDeviceInfo()
    section(
        "CAMERA",
        f"Produit       : {safe(device.getProductName)}",
        f"Nom           : {safe(device.getDeviceName)}",
        f"ID (MxID)     : {info.getDeviceId()}",
        f"Plateforme    : {safe(device.getPlatformAsString)}",
        f"Bootloader    : {safe(device.getBootloaderVersion)}",
        f"USB           : {device.getUsbSpeed().name}  (SUPER = USB 3 5 Gbit/s, HIGH = USB 2 : à corriger)",
    )

    calib = safe(device.readCalibration, default=None)
    if isinstance(calib, dai.CalibrationHandler):
        e = calib.getEepromData()
        section(
            "EEPROM (calibration usine)",
            f"productName   : {e.productName}",
            f"boardName     : {e.boardName}",
            f"boardRev      : {e.boardRev}",
            f"boardConf     : {e.boardConf}",
            f"hardwareConf  : {e.hardwareConf}",
            f"batchName     : {e.batchName}",
        )

    rows = []
    for c in device.getConnectedCameraFeatures():
        rows.append(f"{c.socket.name:6} {c.sensorName:8} {c.width}x{c.height}  autofocus={c.hasAutofocus}")
        if isinstance(calib, dai.CalibrationHandler):
            rows.append(
                f"       HFOV spec {safe(lambda c=c: f'{calib.getFov(c.socket):.1f}')}°, "
                f"HFOV calib {safe(lambda c=c: f'{calib.getFov(c.socket, useSpec=False):.1f}')}°"
            )
    section("CAPTEURS IMAGE", *rows)

    if isinstance(calib, dai.CalibrationHandler):
        section(
            "STEREO",
            f"Écart (baseline) spec  : {safe(lambda: f'{calib.getBaselineDistance():.2f}')} cm",
            f"Écart (baseline) calib : {safe(lambda: f'{calib.getBaselineDistance(useSpecTranslation=False):.2f}')} cm",
        )

    section(
        "IR (projecteur de points + LED)",
        f"Drivers détectés : {safe(device.getIrDrivers)}",
        "Liste vide = pas de modèle Pro, ou caméra alimentée sans assez de courant",
    )
    section("IMU", f"Type : {safe(device.getConnectedIMU)}", f"Firmware : {safe(device.getIMUFirmwareVersion)}")

    # Télémétrie au repos : firmware démarré, aucun pipeline
    time.sleep(2)  # laisse le firmware publier sa première mesure
    readings = []
    for _ in range(args.samples):
        readings.append(snapshot(device))
        time.sleep(1)
    last = readings[-1]
    temps = [r["temp_avg_c"] for r in readings]
    section(
        f"TELEMETRIE AU REPOS ({args.samples} lectures, 1/s, aucun pipeline)",
        describe(last),
        f"Température moyenne min / max : {min(temps):.1f} / {max(temps):.1f} °C",
        "Fréquence d'horloge : non exposée par DepthAI sur RVC2 (voir tools/oak/telemetry.py)",
    )

if shutil.which("lsusb"):
    out = subprocess.run(["lsusb", "-t"], capture_output=True, text=True).stdout
    section("LSUSB -t (la caméra doit être à 5000M)", out.rstrip())

text = "\n".join(lines).lstrip() + "\n"
print(text)
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(text, encoding="utf-8")
print(f"Écrit dans {args.out}")
