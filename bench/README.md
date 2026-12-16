# Benchmark harness

- **L1 (here):** ROS-free, the same replayed frames on every device. Timer = frame in RAM → boxes after NMS, per stage. System monitor (and Pi 5 PMIC power) logged in parallel on the same clock.
- **L2 (TrashLocalisation):** inside ROS on the robot. Timer = image `header.stamp` → `cmd_vel` publish.

Run from the repo root with the venv active and `PYTHONPATH` unset ([README](../README.md#quick-start-clone-to-figures-vm-ubuntu-2204)).

Rules and every number: [docs/protocol.md](../docs/protocol.md). Settings: `protocol.yaml` (frames, warm-up, duration, reps: same on every device) + `configs/<device>.yaml` (variants, and any override).

| Command | What | Output |
|---|---|---|
| `python bench/smoke.py --config bench/configs/pi5-cpu.yaml` | 20 frames per variant, prints p50 | stdout |
| `python bench/run.py --config … --idle` | ≥ 60 s idle baseline | `results/raw/<device>/idle/<utc>/` |
| `python bench/run.py --config … --variant <v> --rep 0` | one variant, one repetition | `results/raw/<device>/<v>/<utc>-rep0/{frames,system}.csv, meta.json` |
| `python bench/sweep.py --config …` | idle + all variants × reps, interleaved. A crashing variant is logged, the rest still runs | same |
| `bash bench/device.sh <config> [--reps N]` | **on a Pi, the one command**: sweep, then `parse-hef` (Hailo), then accuracy of every variant; prints the `scp` line | all of the above for that device |
| `python bench/run.py --config … --variant <v> --rate 2` | paced: one frame per tick after warm-up, for power/CPU at the robot's rate (R1). Own row in `summary.csv` (`rate_hz`, 0 = flat-out) | `…/<utc>-2hz/` (`<utc>-rep<k>-2hz/` with `--rep k`) |
| `python bench/run.py --config … --variant <v> --duration-s 1800` | stability run (R8), not a repetition | `…/<utc>-stability/`, then `results/stability.csv` |
| `python bench/accuracy.py --device vm --variant <v> --split data/splits/coco-eval.txt --ann data/coco/annotations/coco-eval-subset.json` | mAP, P/R/F1 on the device's output | `results/raw/<device>/accuracy/<v>.json` |
| `python bench/analyze.py [--meter one.csv]` | tables + figures from raw logs only | `results/summary.csv`, `results/accuracy.csv`, `results/figures/` |
| `bash bench/dryrun.sh models\|measure` | the whole VM dry run in one command: `models` builds every model file, `measure` runs accuracy, latency, tables, figures and the mission check (~30 min) | `models/files/` or `results/` |
| `python bench/mission.py` | mission inputs (`mission.yaml`: value, source, status) → requirements: mission time per surface × cans, R1 rate, R2 latency, R7 sight distance vs rate, then pass/fail + autonomy per robot config (`--device vm`: dry run) | `results/mission/` |

Power: `power.py`. Pi 5 PMIC is read automatically. Inline meter (JT-TC66C via rd-usb, 1 Hz): save its CSV export in `results/meter/`, `analyze.py` reads every file there and matches each run by time (laptop and Pi clocks both on internet time).
