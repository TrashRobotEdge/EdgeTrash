"""
Test de détection d'objets sur une OAK-D Pro (RVC2) avec DepthAI v3.

Installation :  bash setup/setup.sh --config oak   (ou : pip install depthai opencv-python)
Lancement   :  python tools/oak/oak_detect.py            -> modèle pré-entraîné du Hub (yolov6-nano, COCO)
               python tools/oak/oak_detect.py mon_modele.rvc2.tar.xz   -> ton propre modèle converti
Quitter     :  touche q
"""

import sys

import cv2
import depthai as dai

# 1. Vérifier que la caméra est détectée
devices = dai.Device.getAllAvailableDevices()
if not devices:
    sys.exit("Aucune caméra OAK détectée : vérifie le câble USB-C (USB3, branché en direct).")
print(f"Caméra(s) détectée(s) : {[d.getDeviceId() for d in devices]}")

# 2. Choisir le modèle : NN Archive locale si fournie, sinon modèle du Luxonis Hub
if len(sys.argv) > 1:
    model = dai.NNArchive(sys.argv[1])
    print(f"Modèle local : {sys.argv[1]}")
else:
    model = dai.NNModelDescription("yolov6-nano")  # téléchargé au 1er lancement (internet requis)
    print("Modèle du Hub : yolov6-nano (80 classes COCO)")

# 3. Construire le pipeline : caméra couleur -> réseau de détection
with dai.Pipeline() as pipeline:
    camera = pipeline.create(dai.node.Camera).build()
    nn = pipeline.create(dai.node.DetectionNetwork).build(camera, model)
    labels = nn.getClasses() or []

    q_frames = nn.passthrough.createOutputQueue()  # image vue par le réseau
    q_dets = nn.out.createOutputQueue()  # détections

    pipeline.start()  # envoie firmware + modèle à la caméra par USB

    while pipeline.isRunning():
        frame = q_frames.get().getCvFrame()
        detections = q_dets.get().detections
        h, w = frame.shape[:2]

        for d in detections:  # coordonnées normalisées entre 0 et 1
            x1, y1, x2, y2 = int(d.xmin * w), int(d.ymin * h), int(d.xmax * w), int(d.ymax * h)
            name = labels[d.label] if d.label < len(labels) else str(d.label)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} {d.confidence:.0%}", (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        cv2.imshow("OAK-D Pro - detection", frame)
        if cv2.waitKey(1) == ord("q"):
            break
