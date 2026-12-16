"""
Test 2 - Détection + position 3D (SpatialDetectionNetwork, OAK-D Pro, DepthAI v3).

Pour chaque objet détecté, affiche sa position X, Y, Z (en m) par rapport à la caméra
et sa distance réelle. Affiche aussi les FPS.

Touches :  p = enregistrer les mesures actuelles (défaut : docs/hardware/oak-logs/mesures.csv)
           i = projecteur de points IR on/off     q = quitter
Options :  --classes bottle cup     ne garder que certaines classes
           --model chemin.rvc2.tar.xz   utiliser ton propre modèle (sinon yolov6-nano du Hub)
           --shaves 6                    SHAVE alloués au réseau (défaut 7, le maximum ici)
           --out chemin.csv              fichier des mesures (défaut : docs/hardware/oak-logs/mesures.csv)

Lancement : python tools/oak/oak_spatial.py --classes bottle cup
Repère caméra : X vers la droite, Y vers le haut, Z vers l'avant (profondeur).
"""

import argparse
import csv
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import depthai as dai

parser = argparse.ArgumentParser()
parser.add_argument("--classes", nargs="*", help="classes à garder, ex : bottle cup")
parser.add_argument("--model", help="NN Archive RVC2 locale (.tar.xz)")
parser.add_argument("--shaves", type=int, default=7, help="nombre de SHAVE pour le réseau (7 max avec la stéréo, défaut 7)")
parser.add_argument(
    "--out",
    type=Path,
    default=Path(__file__).resolve().parents[2] / "docs" / "hardware" / "oak-logs" / "mesures.csv",
    help="CSV des mesures (touche p), quel que soit le dossier de lancement",
)
args = parser.parse_args()

# On charge l'archive explicitement pour pouvoir choisir le nombre de SHAVE
if args.model:
    archive = dai.NNArchive(args.model)
else:
    archive = dai.NNArchive(dai.getModelFromZoo(dai.NNModelDescription("yolov6-nano", platform="RVC2")))

with dai.Pipeline() as pipeline:
    # Caméra couleur + paire stéréo
    cam_rgb = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
    stereo.setLeftRightCheck(True)
    stereo.setSubpixel(True)
    stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)  # profondeur alignée sur l'image couleur
    left.requestOutput((640, 400)).link(stereo.left)
    right.requestOutput((640, 400)).link(stereo.right)

    # Détection + profondeur -> coordonnées 3D, calculées dans la caméra
    nn = pipeline.create(dai.node.SpatialDetectionNetwork).build(cam_rgb, stereo, archive)
    # La caméra couleur et la stéréo occupent des tranches CMX : il en reste 7 pour le réseau.
    # Un "superblob" contient le modèle pour plusieurs nombres de SHAVE : on choisit le bon.
    if archive.getModelType() == dai.ModelType.SUPERBLOB:
        nn.setNNArchive(archive, args.shaves)
    else:
        print("Attention : blob simple, nombre de SHAVE fixé à la compilation (--shaves ignoré)")
    nn.setBoundingBoxScaleFactor(0.5)  # mesure la profondeur au centre du rectangle (évite le sol)
    nn.setDepthLowerThreshold(100)  # ignore < 10 cm
    nn.setDepthUpperThreshold(5000)  # ignore > 5 m
    nn.input.setBlocking(False)
    labels = nn.getClasses() or []

    q_rgb = nn.passthrough.createOutputQueue(maxSize=4, blocking=False)
    q_det = nn.out.createOutputQueue(maxSize=4, blocking=False)

    pipeline.start()
    device = pipeline.getDefaultDevice()
    dot_on = False
    device.setIrLaserDotProjectorIntensity(0.0)

    frame_times = []
    while pipeline.isRunning():
        frame = q_rgb.get().getCvFrame()
        detections = q_det.get().detections
        h, w = frame.shape[:2]

        # FPS sur les 30 dernières images
        frame_times = (frame_times + [time.time()])[-30:]
        fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0

        current = []
        for d in detections:
            name = labels[d.label] if d.label < len(labels) else str(d.label)
            if args.classes and name not in args.classes:
                continue
            c = d.spatialCoordinates  # en mm
            x, y, z = c.x / 1000, c.y / 1000, c.z / 1000  # en m
            dist = math.sqrt(x * x + y * y + z * z)
            current.append((name, d.confidence, x, y, z, dist))

            x1, y1, x2, y2 = int(d.xmin * w), int(d.ymin * h), int(d.xmax * w), int(d.ymax * h)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            lines = [
                f"{name} {d.confidence:.0%}",
                f"X {x:+.2f}  Y {y:+.2f}  Z {z:.2f} m",
                f"distance {dist:.2f} m" if z > 0 else "profondeur invalide",
            ]
            for i, t in enumerate(lines):
                cv2.putText(frame, t, (x1 + 3, y1 + 15 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        cv2.putText(frame, f"{fps:.1f} FPS  |  IR {'ON' if dot_on else 'OFF'}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        cv2.imshow("Detection spatiale", frame)

        key = cv2.waitKey(1)
        if key == ord("q"):
            break
        elif key == ord("i"):
            dot_on = not dot_on
            device.setIrLaserDotProjectorIntensity(1.0 if dot_on else 0.0)
        elif key == ord("p") and current:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with open(args.out, "a", newline="") as f:
                writer = csv.writer(f)
                if f.tell() == 0:
                    writer.writerow(["horodatage", "classe", "confiance", "x_m", "y_m", "z_m", "distance_m", "ir"])
                for row in current:
                    writer.writerow(
                        [datetime.now().isoformat(timespec="seconds"), row[0], f"{row[1]:.2f}", *(f"{v:.3f}" for v in row[2:]), int(dot_on)]
                    )
            print(f"{len(current)} mesure(s) enregistrée(s) dans {args.out}")
