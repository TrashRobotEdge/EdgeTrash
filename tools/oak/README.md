# tools/oak : tests interactifs de l'OAK-D Pro

Scripts à lancer **à la main, caméra branchée**, pour vérifier la caméra avant le benchmark (#5 dans [docs/protocol.md](../../docs/protocol.md) : profondeur minimale, FOV, qualité de la profondeur).
Ils ne font pas partie du benchmark L1 (`bench/`) et pytest ne les lance pas (`testpaths = ["tests"]`).

Prérequis : `bash setup/setup.sh --config oak` (DepthAI v3 + règle udev), OAK sur un port **USB 3 bleu** (5000M). Il faut un écran : chaque script ouvre une fenêtre OpenCV.

| Script | Ce qu'il montre | Touches |
|---|---|---|
| `oak_detect.py [modele.rvc2.tar.xz]` | Détection sur l'image couleur (yolov6-nano du Hub par défaut) | `q` quitter |
| `oak_depth.py [--extended]` | Carte de profondeur, % de pixels valides, distance au point cliqué (médiane 10x10 px) | `i` points IR, `f` LED IR, `q` |
| `oak_spatial.py [--classes bottle cup] [--model …] [--shaves 7] [--out …]` | Détection + position X, Y, Z (m) de chaque objet, FPS | `p` enregistrer, `i` points IR, `q` |
| `oak_facts.py [--out …]` | Fiche d'identité de la caméra (modèle, USB, capteurs, HFOV, écart stéréo, IR, IMU) + télémétrie au repos → `oak-logs/oak-facts.txt`. Sans écran | — |
| `oak_thermal.py [--idle 120] [--load 600] [--cooldown 60] [--ir] [--fps 15] [--nn-queue 1]` | Test thermique en 3 phases, 1 ligne/s → `oak-logs/oak-thermal-<date>.csv`. Sans écran | `Ctrl+C` arrêter |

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

## Température, fréquence, RAM : ce que la caméra expose
Tout est lu **sur la caméra** par DepthAI (`tools/oak/telemetry.py`), le firmware publie une mesure par seconde. Rien à lire côté hôte : `bench/monitor.py` mesure l'hôte (Pi), pas l'OAK.

| Grandeur | Appel DepthAI v3 | Détail |
|---|---|---|
| Température (°C) | `device.getChipTemperature()` | 4 capteurs + moyenne : `css` (CPU LEON CSS), `mss` (média, ISP), `upa` (SHAVE, donc le réseau), `dss` (DDR) |
| Charge CPU (%) | `getLeonCssCpuUsage()`, `getLeonMssCpuUsage()` | Les 2 processeurs LEON. CSS : USB/XLink, IMU, 3A. MSS : ordonnancement, SHAVE |
| RAM (MiB) | `getDdrMemoryUsage()` | DDR LPDDR4 : 512 Mo physiques, 333 MiB visibles avec DepthAI 3.12 (mesuré le 16/12 ; le firmware garde le reste) |
| SRAM interne | `getCmxMemoryUsage()` | CMX 2,5 MiB, partagée réseau / ISP / stéréo (limite des 7 SHAVE) |
| Tas des LEON | `getLeonCssHeapUsage()`, `getLeonMssHeapUsage()` | |
| **Fréquence d'horloge** | **aucun** | Non exposée sur RVC2, pas de drapeau de throttling non plus : la puce tourne jusqu'à 105 °C puis la caméra s'éteint. Pour voir un ralentissement : fps et latence du réseau dans le temps (`oak_thermal.py`) |

Protocole conseillé (comme le Pi 4, `docs/hardware/pi4-logs/RESULTS.md`) : `oak_facts.py` une fois, puis `oak_thermal.py` sans IR, puis `--ir`. Noter l'alimentation (USB du Pi ou adaptateur en Y 5 V / 3 A), la température ambiante et le refroidissement, puis résumer dans `docs/hardware/oak-logs/RESULTS.md`.

## Notes
- Le projecteur de points IR consomme beaucoup : alimentation 5 V / 3 A (adaptateur en Y) recommandée.
- `oak_spatial.py` : 7 SHAVE max pour le réseau quand la caméra couleur et la stéréo tournent. `--shaves` ne marche qu'avec une NN Archive « superblob ».
