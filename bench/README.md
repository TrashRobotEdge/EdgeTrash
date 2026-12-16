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
| `python bench/sweep.py --config …` | idle + all variants × reps, interleaved | same |
| `python bench/run.py --config … --variant <v> --rate 2` | paced: one frame per tick after warm-up, for power/CPU at the robot's rate (R1). Own row in `summary.csv` (`rate_hz`, 0 = flat-out) | `…/<utc>-rep<k>-2hz/` |
| `python bench/run.py --config … --variant <v> --duration-s 1800` | stability run (R8), not a repetition | `…/<utc>-stability/`, then `results/stability.csv` |
| `python bench/live_oak.py --config bench/configs/oak.yaml [--variant <v>] [--fps 5 10 15 20]` | **OAK alone, live camera** (#62): idle + every OAK variant × camera rate × reps (rate = `rate_hz`, figure `rate_oak-live.png`), the robot's workload (RGB + stereo + our .blob), host decode only. Timer = capture → detections; camera input queue of 1 | `results/raw/oak-live/<v>/<utc>-rep<k>/`, same files as run.py |
| `python bench/accuracy.py --device vm --variant <v> --split data/splits/coco-eval.txt --ann data/coco/annotations/coco-eval-subset.json` | mAP, P/R/F1 on the device's output | `results/raw/<device>/accuracy/<v>.json` |
| `python bench/analyze.py [--meter meter.csv]` | tables + figures from raw logs only | `results/summary.csv`, `results/accuracy.csv`, `results/figures/` |
| `bash bench/dryrun.sh models\|measure` | the whole VM dry run in one command: `models` builds every model file, `measure` runs accuracy, latency, tables, figures and the mission check (~30 min) | `models/files/` or `results/` |
| `python bench/mission.py` | mission inputs (`mission.yaml`: value, source, status) → requirements: mission time per surface × cans, R1 rate, R2 latency, R7 sight distance vs rate, then pass/fail + autonomy per robot config (`--device vm`: dry run) | `results/mission/` |

OAK variants: the host can't see the camera's chip, so `run.py` also logs the OAK's own sensors in `system.csv` (`oak_*`: temperature per block, LEON CPU load, DDR/CMX/heap memory; `edgetrash/backends/oak_telemetry.py`), and `analyze.py` adds `oak_temp_max_c`, `oak_upa_max_c`, `oak_cpu_css_pct`, `oak_cpu_mss_pct`, `oak_ddr_peak_mib`, `oak_cmx_peak_mib` to `summary.csv`. The OAK exposes no clock frequency: a slowdown shows as latency drift (`--duration-s` stability run). Measured once by hand: `docs/hardware/oak-logs/RESULTS.md`.

Power: `power.py`. Pi 5 PMIC is read automatically. The inline meter's export format is still open (#6): until then, give `analyze.py` a CSV `t_unix,watts`.
