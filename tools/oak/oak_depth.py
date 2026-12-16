"""
Test 1 - Qualité de la carte de profondeur (OAK-D Pro, DepthAI v3).

Affiche la carte de profondeur en couleur et l'image IR de la caméra droite.
- Clic gauche sur la carte : distance mesurée à cet endroit (médiane sur 10x10 px)
- Pourcentage de pixels valides : indique les "trous" (zones sans mesure)

Touches :  i = projecteur de points IR on/off   f = LED IR on/off   q = quitter
Options :  --extended   active l'extended disparity (distance minimale plus courte)

Lancement : python tools/oak/oak_depth.py
Note : le projecteur IR consomme beaucoup -> alimentation 5V/3A (adaptateur en Y) recommandée.
"""

import argparse

import cv2
import depthai as dai
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--extended", action="store_true", help="extended disparity (objets proches)")
args = parser.parse_args()

MAX_DEPTH_MM = 5000  # au-delà, affiché en "loin" (sert uniquement à la colorisation)
clicked = None  # point cliqué (x, y)


def on_click(event, x, y, flags, param):
    global clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked = (x, y)


def colorize(depth):
    """uint16 (mm) -> image couleur, pixels sans mesure en noir."""
    d = np.clip(depth, 0, MAX_DEPTH_MM).astype(np.float32)
    img = cv2.applyColorMap((255 - d / MAX_DEPTH_MM * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[depth == 0] = 0
    return img


with dai.Pipeline() as pipeline:
    # Caméras noir et blanc gauche (CAM_B) et droite (CAM_C), en 640x400
    left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
    stereo.setLeftRightCheck(True)  # supprime les mesures incohérentes (bords d'objets)
    stereo.setSubpixel(True)  # meilleure précision à distance
    stereo.setExtendedDisparity(args.extended)

    left.requestOutput((640, 400)).link(stereo.left)
    right.requestOutput((640, 400)).link(stereo.right)

    q_depth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)
    q_right = stereo.rectifiedRight.createOutputQueue(maxSize=4, blocking=False)

    pipeline.start()
    device = pipeline.getDefaultDevice()
    dot_on, flood_on = False, False
    device.setIrLaserDotProjectorIntensity(0.0)
    device.setIrFloodLightIntensity(0.0)

    cv2.namedWindow("Profondeur")
    cv2.setMouseCallback("Profondeur", on_click)
    print(f"Extended disparity : {'ON' if args.extended else 'OFF'}")

    while pipeline.isRunning():
        depth = q_depth.get().getFrame()  # tableau uint16, distances en mm
        mono = q_right.get().getCvFrame()

        view = colorize(depth)
        valid = np.count_nonzero(depth) / depth.size * 100
        info = f"Pixels valides : {valid:.0f}%  |  Points IR : {'ON' if dot_on else 'OFF'}  |  LED IR : {'ON' if flood_on else 'OFF'}"
        cv2.putText(view, info, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        if clicked:
            x, y = clicked
            roi = depth[max(y - 5, 0) : y + 5, max(x - 5, 0) : x + 5]
            roi = roi[roi > 0]
            txt = f"{np.median(roi) / 1000:.3f} m" if roi.size else "pas de mesure"
            cv2.drawMarker(view, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(view, txt, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Profondeur", view)
        cv2.imshow("Camera droite (IR visible)", mono)

        key = cv2.waitKey(1)
        if key == ord("q"):
            break
        elif key == ord("i"):
            dot_on = not dot_on
            device.setIrLaserDotProjectorIntensity(1.0 if dot_on else 0.0)
        elif key == ord("f"):
            flood_on = not flood_on
            device.setIrFloodLightIntensity(1.0 if flood_on else 0.0)
