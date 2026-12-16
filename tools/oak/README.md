# tools/oak : tests interactifs de l'OAK-D Pro

Scripts à lancer **à la main, caméra branchée**, pour vérifier la caméra avant le benchmark (#5 dans [docs/protocol.md](../../docs/protocol.md) : profondeur minimale, FOV, qualité de la profondeur).
Ils ne font pas partie du benchmark L1 (`bench/`) et pytest ne les lance pas (`testpaths = ["tests"]`).

Prérequis : `bash setup/setup.sh --config oak` (DepthAI v3 + règle udev), OAK sur un port **USB 3 bleu** (5000M). Il faut un écran : chaque script ouvre une fenêtre OpenCV.

| Script | Ce qu'il montre | Touches |
|---|---|---|
| `oak_detect.py [modele.rvc2.tar.xz]` | Détection sur l'image couleur (yolov6-nano du Hub par défaut) | `q` quitter |
| `oak_depth.py [--extended]` | Carte de profondeur, % de pixels valides, distance au point cliqué (médiane 10x10 px) | `i` points IR, `f` LED IR, `q` |
| `oak_spatial.py [--classes bottle cup] [--model …] [--shaves 7] [--out …]` | Détection + position X, Y, Z (m) de chaque objet, FPS | `p` enregistrer, `i` points IR, `q` |

Lancement depuis la racine du repo, venv activé :
```bash
python tools/oak/oak_detect.py
python tools/oak/oak_depth.py --extended
python tools/oak/oak_spatial.py --classes bottle cup
```

## Mesures
`oak_spatial.py` ajoute une ligne par objet dans **`docs/hardware/oak-logs/mesures.csv`** à chaque appui sur `p` (quel que soit le dossier de lancement ; `--out` pour changer).
Colonnes : `horodatage, classe, confiance, x_m, y_m, z_m, distance_m, ir`. Le fichier est petit : on le commit, comme `docs/hardware/pi4-logs/`.
Noter à côté (dans le commit ou un `RESULTS.md`) la distance réelle mesurée au mètre ruban, l'éclairage et l'alimentation.

## Notes
- Le projecteur de points IR consomme beaucoup : alimentation 5 V / 3 A (adaptateur en Y) recommandée.
- `oak_spatial.py` : 7 SHAVE max pour le réseau quand la caméra couleur et la stéréo tournent. `--shaves` ne marche qu'avec une NN Archive « superblob ».
