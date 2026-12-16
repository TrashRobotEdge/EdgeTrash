# Setup: one script, every device

`bash setup/setup.sh` asks which config the machine is, installs exactly that (pinned versions), prints versions and runs a smoke test (`vm-hailo`: no smoke test). On Pis it also sets the CPU governor and downloads the models and COCO images. Re-run it any time: it only adds what's missing.

| Config | Machine | Installs | Checks |
|---|---|---|---|
| `pi4-cpu` | Pi 4 | ONNX Runtime, LiteRT, TVM | board is a Pi 4, Trixie |
| `pi5-cpu` | Pi 5 | same | board is a Pi 5, Trixie |
| `pi5-hailo` | Pi 5 + Hailo-8L | `hailo-all` (apt, HailoRT 4.23.0, held so apt upgrades don't move it), venv sees its Python binding | `hailortcli fw-control identify`, PCIe link |
| `oak` | any Pi with the OAK-D Pro | DepthAI 3.12.2 + udev rule | OAK found, USB 3 (5000M) |
| `vm-dev` | VM / laptop | training + export + compile tools (not TVM: compiled on the Pis), pre-commit. ARM: no export tools (x86_64 wheels only), downloads the prebuilt models instead | asks to download COCO val2017 (1 GB) for the dry run |
| `vm-hailo` | x86_64 VM / laptop | Hailo Dataflow Compiler 3.33.0 + Model Zoo v2.17 in `.venv-hailo` | needs the DFC wheel (below) |

## Class day runbook (Pi)
Before: SD card flashed with Raspberry Pi Imager, *Raspberry Pi OS (64-bit)* Trixie ([ADR 0001](../docs/decisions/0001-one-os-raspberry-pi-os.md)). In *OS customisation*: hostname (`pi4-trash`, `pi5-trash`), user + password, **Wi-Fi = the phone hotspot** (with data: the Pi downloads packages, models and images), **enable SSH**. Pi 4: fan on (it throttles after ~4 min without one, [results](../docs/hardware/pi4-logs/RESULTS.md)). Inline meter between the power supply and the Pi.

**1. Connect** from the laptop: `ssh <user>@<pi-ip>` (IP from the phone's hotspot list; `<host>.local` may not resolve from a VirtualBox VM).

**2. Install, once per Pi** (re-run any time, it only adds what's missing):
```bash
sudo apt install -y git
git clone https://github.com/TrashRobotEdge/EdgeTrash.git ~/EdgeTrash && cd ~/EdgeTrash
bash setup/setup.sh --config pi5-hailo
```
- Pi 5: `pi5-hailo` (the first time it asks for `sudo reboot`: reboot, ssh back, same line again). `pi5-cpu` shares its venv and also installs the `tvm` extra (apache-tvm): run it before compiling TVM in S4.
- Pi 4: `pi4-cpu`, then `oak` with the OAK in a blue USB 3 port.
- Success = green `[ok]` lines, models and 500 COCO images downloaded, then one `[ok] <variant> p50 … ms` per variant. `[--]` for TVM is normal (compiled in S4). **Any `[FAIL]` or `[XX]`: stop, send the output.**

**3. Measure, one config at a time.** Start the meter log (rd-usb on the laptop) first, then on the Pi:
```bash
cd ~/EdgeTrash && git pull && nohup bash bench/device.sh pi5-hailo --reps 1 > device.log 2>&1 &
exit    # log out: nothing else may run during a measurement (protocol §5)
```
- Order: Pi 5 → `pi5-hailo`, then `pi5-cpu`. Pi 4 → `pi4-cpu`, then `oak`. First session `--reps 1`; the protocol's 5 reps: no `--reps`.
- Progress (new ssh): `tail -f ~/EdgeTrash/device.log`. Lines in order: `idle -> …` (60 s doing nothing: idle power), one `<variant> rep 0: p50 … p95 … (N frames)` per variant, accuracy (`1/500 … 500/500` then a JSON line with mAP, precision, recall, F1) per variant, then `== done` and the `scp` line for the laptop.
- When it says done: stop the meter log and save its CSV export as `results/meter/<device>-<yyyymmdd>.csv` on the laptop.

**4. Back on the laptop** (EdgeTrash folder, venv active):
```bash
scp -r <user>@<pi-ip>:~/EdgeTrash/results/raw/<device> results/raw/   # the line device.sh printed
python bench/analyze.py                                               # results/summary.csv, accuracy.csv, figures/
git add results && git commit -m "feat(results): <device> first pass"
```
TVM (S4): `compile_tvm.py` on the Pi changes `models/manifest.yaml`: bring it back with `scp` too and check `git diff models/manifest.yaml` shows only the new `*-tvm_*` entries.

What each file holds: [bench/README.md](../bench/README.md).

## Hailo Dataflow Compiler (to build our own `.hef`)
Only needed on the machine that compiles (VM/laptop), never on the Pi. It must be **DFC 3.33.0**: Hailo Model Zoo v2.17 pairs it with HailoRT 4.23.0, which is what Raspberry Pi OS Trixie ships. A `.hef` from a newer DFC may not run on an older HailoRT.
1. **Account:** https://hailo.ai/developer-zone/request-access/ (the "Sign up" link on https://hailo.ai/developer-zone/). Use your university email, Université Côte d'Azur, education/student project. Confirm the email. Download access may not be instant.
2. **Log in:** https://hailo.ai/authorization/
3. **Download:** https://hailo.ai/developer-zone/software-downloads/ → filters *Device: Hailo-8/8L · Software Package: Dataflow Compiler · Architecture: x86 · OS: Linux · Python: 3.10*. The list shows only the latest (3.34): top right **"Filter by:" → "Archive"**, then pick **3.33.0**. Keep the exact file name.
4. **Install:** `bash setup/setup.sh --config vm-hailo --dfc ~/Downloads/<the wheel>.whl`
5. **Compile:** `.venv-hailo/bin/python models/compile_hailo.py --variant yolov8n-coco-640-fp32-onnx --calib data/splits/coco-calib.txt`

If 3.33.0 isn't listed even in *Archive*, the account may lack access: ask on community.hailo.ai. **Don't take 3.34.** Until then, `python models/compile_hailo.py --zoo yolov8n` gets Hailo's pre-compiled reference `.hef` (a vendor reference, not our model).

## When it fails
Write it in [docs/problems.md](../docs/problems.md) (symptom → diagnosis → alternatives). Known ones:
- Hailo not answering after the first install → reboot.
- `git pull` refuses (files in the way): results already copied to the laptop can be deleted on the Pi, then pull again.
- OAK not found → replug after the udev rule, use a blue USB 3 port.
- Governor back to `ondemand` after a reboot → re-run the script (`bench/run.py` warns).
- No internet on the Pi: `setup.sh` can't work (apt, PyPI). Use a hotspot with data. `setup/bundle.sh` (USB stick) is the old path, only worth it if model downloads are blocked. And `fetch.sh` needs GitHub even when the model files are already there, so the bundle doesn't make an offline setup work today.
