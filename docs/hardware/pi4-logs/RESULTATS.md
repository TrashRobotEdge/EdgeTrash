# Raspberry Pi 4 B : tests de puissance et de température (2026-12-09)

Fiche matériel complète : [`../RaspBerryPi4B.md`](../RaspBerryPi4B.md).

## Montage

- **Carte** : Raspberry Pi 4 Model B Rev 1.5, 4 Go, Raspberry Pi OS 64 bits (Debian 13), governor `ondemand`.
- **Alimentation** : officielle Raspberry Pi 15,3 W USB-C, KSA-15E-051300HE (5,1 V / 3,0 A).
- **Mesure** : wattmètre USB-C JT-TC66C branché entre l'alimentation et la Pi. Mesures à 1 Hz en Bluetooth avec rd-usb v1.24.2 (Windows).
- **Refroidissement** : dissipateurs passifs à ailettes sur le SoC et d'autres puces, pas de ventilateur.
- **Conditions** : rien de branché en USB. Température de la clé ≈ 28 °C (ambiante, approximative).
- **Côté Pi** : un script enregistre toutes les 2 s la température du SoC, la fréquence ARM et `get_throttled`.

## Protocole (script `~/power-test.sh` sur la Pi)

1. Repos : 2 min
2. Charge : 10 min sur les 4 cœurs
3. Refroidissement : 1 min

Deux essais :

| Essai | Charge | Mesure de puissance |
|---|---|---|
| 1 (09:58–10:11) | 4 × `yes > /dev/null` (calcul entier léger) | non enregistrée |
| 2 (10:30–10:43) | `stress-ng --cpu 4 --cpu-method matrixprod --timeout 600s` | TC66C, 1 Hz |

## Essai 2 : stress-ng (référence)

### Puissance (TC66C)

| Phase | P moy. | P max | V moy. / min | I moy. / max | Énergie |
|---|---|---|---|---|---|
| Repos (2 min) | **1,70 W** | 2,27 W | 5,228 / 5,215 V | 0,33 / 0,44 A | 56 mWh |
| Charge 4 cœurs (10 min) | **5,48 W** | **5,96 W** | 5,136 / 5,124 V | 1,07 / 1,16 A | 911 mWh |
| Refroidissement (1 min) | 1,93 W | 5,42 W | 5,221 / 5,138 V | 0,37 / 1,06 A | 31 mWh |

### Température et fréquence (relevées par la Pi)

| Phase | Temp. min / max / moy. | Fréq. ARM | `get_throttled` vus |
|---|---|---|---|
| Repos | 38,4 / 39,9 / 39,3 °C | 600–1800 MHz | 0x0 |
| Charge | 41,8 / **84,2** / 78,1 °C | **1580**–1800 MHz | 0x0 → 0x80000 → 0x80008 → 0xe0000 / 0xe0008 |
| Refroidissement | 60,3 / 83,2 / 66,8 °C | 600–1800 MHz | 0xe0000 / 0xe0008 |

- **`get_throttled` en fin d'essai** : `0xe0000` (il valait `0x0` juste avant).
- **Throttling** :
  - limite thermique douce (80 °C) atteinte au bout de **3 min 41 s** de charge ;
  - premières baisses de fréquence 14 s plus tard ;
  - fréquence sous 1750 MHz pendant environ **40 %** des 10 min ;
  - sur les 2 dernières minutes : 1698 MHz en moyenne, à 83,1 °C.
- **Débit CPU** : 63 273 bogo ops en 600 s, soit **105,4 bogo ops/s**. Valeur de référence pour comparer après un changement de refroidissement.

## Essai 1 : `yes` (charge légère)

| Phase | Temp. min / max / moy. | Fréq. ARM | `get_throttled` |
|---|---|---|---|
| Repos | 37,0 / 38,9 / 37,8 °C | 600–1800 MHz | 0x0 |
| Charge | 41,8 / 72,0 / 65,8 °C | 1800 MHz en continu | 0x0 |
| Refroidissement | 52,5 / 69,6 / 58,4 °C | 600–1800 MHz | 0x0 |

Aucun throttling dans cet essai : une charge entière simple chauffe nettement moins que matrixprod.

## Conclusions

1. **Consommation** : environ **1,7 W au repos** et **5,5 W en charge CPU maximale** (pic à 6 W). C'est la Pi seule, sans caméra ni accessoire USB.
2. **Alimentation suffisante** : 1,16 A au maximum pour 3 A disponibles, tension toujours ≥ 5,12 V, aucun indicateur de sous-tension.
3. **Refroidissement insuffisant en charge prolongée** : les dissipateurs passifs ne suffisent pas. La Pi atteint 84 °C et descend jusqu'à 1580 MHz. Pour les benchmarks d'inférence :
   - enregistrer `get_throttled` et la fréquence (le bench le fait, `bench/monitor.py`) ;
   - ajouter un ventilateur, puis refaire ce même test pour comparer (105,4 bogo ops/s, throttling).
4. **Le type de charge compte** : `yes` reste à 72 °C sans throttling, matrixprod throttle. Une inférence ONNX (calcul flottant NEON) se rapprochera sans doute plus de matrixprod.

## À faire

- Installer le repo EdgeTrash sur la Pi (`setup/setup.sh --config pi4-cpu`), puis :
  - mesurer les versions ONNX Runtime / LiteRT / TVM et lancer `bench/smoke.py` ;
  - refaire le test de puissance avec une phase d'inférence (`bench/run.py`).
- Rejouer l'essai 2 avec un ventilateur.

## Fichiers bruts (ce dossier)

| Fichier | Contenu |
|---|---|
| `pi4-power-stress-tc66c.csv` | export rd-usb de l'essai 2, 1 ligne/s (colonne `Unix time` alignée sur la Pi à environ 1 s près) |
| `pi4-power-phases-stress.txt` | horodatages des phases de l'essai 2, `get_throttled` final |
| `pi4-thermal-stress.csv` | essai 2, toutes les 2 s : `epoch,temp_°C,freq_arm_Hz,throttled` |
| `power-test-stress.log` | sortie du script de l'essai 2 (métriques stress-ng) |
| `pi4-power-phases.txt`, `pi4-thermal.csv`, `power-test.log` | mêmes fichiers pour l'essai 1 |
| `pi4-facts.txt` | infos système relevées au repos |
