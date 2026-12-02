# Benchmark protocol

> Written **before** measuring (Benchmarking p.21). Built from the team's draft (26/11) + feedback grounded in the slides (end of this file).
> Rule: every number is **derived** (formula shown), **measured** (command + results file), or marked **to decide** / **to measure**.
> Slide refs: "p.N" = `edge-ai-labs/Benchmarking.pdf`, "EA1 p.N" = `EA1-edge_ai_intro.pdf`, "AS1 p.N" = `AS1-autonomous_systems_introduction.pdf`.

## Open decisions (the team decides in #7, then `bench/mission.yaml` and the numbers below follow)
| # | Decision | Proposal | Because |
|---|---|---|---|
| D1 | **Decision step** = max distance driven between two decisions | 2 cm (estimate) | Sets R1. With the detector in the loop, every move uses a fresh detection |
| D2 | **Stop margin** = distance at which the robot must have decided | 5 cm (estimate) | Sets R2 |
| D3 | Autonomy on one battery | **60 min (decided)** | Mission requirement (professor 02/12: battery autonomy is hard) |
| D4 | Quality gate | mAP@0.5:0.95 drop ≤ **1 point** vs FP32 | p.31 "e.g. > 1 % drop". Points, not relative % |
| D5 | Recall target | from the mission: ≥ 95 % of cans picked. Pass = Wilson 95 % **lower bound** ≥ target | A point estimate on a few hundred cans can't prove 95 % (p.31: ± 95 % CI) |
| D6 | Architectures (issue #11) | YOLOv8n, YOLO11n, YOLOv5nu + SSDLite-MobileNetV3 | All fine-tuned on our cans. Same Ultralytics training for 3, a different family for the 4th (p.24) |
| D7 | Dataset size | ≥ 400 test can **instances** (± 3 pts at 90 % recall), more around 1–1.5 m, ≥ 200 negative frames | Sets the width of the recall bounds (D5) and of each distance bin (R7) |
| D8 | Hailo PCIe link | leave the default, record it | Gen 2 vs Gen 3 changes results (p.19, p.28) |
| D9 | Colour vs grayscale | second priority, only if time | Costs one fine-tune per model |
| D10 | One OS on both Pis | Raspberry Pi OS Trixie | [ADR 0001](decisions/0001-one-os-raspberry-pi-os.md) (proposed, 3 checks pending) |
| D11 | Approach strategy | **detector in the control loop** (decided 02/12) | TrashLocalisation ADR 0005 (#68) writes the team's because. Makes rate, latency and min range hard requirements |
| D12 | Robot configs compared | **Pi4 + detector on the OAK · Pi4 + CPU · Pi5 + Hailo** (decided 02/12) | The three ways our hardware can run the detector on the robot |

## 1. Goal: from the mission to the abacus axes (p.22–23)
The professor (02/12): requirements come from a **mission**, then the benchmark follows. We read the abacus backwards: start from the mission, derive what the detector must do, list the configs that do it (p.22).

**Chain:** mission → robot (time, speed) → perception (rate, latency, range) → model + dataset → benchmark axes. Every input is in `bench/mission.yaml` with its source and status (decided / estimate / to measure). `python bench/mission.py` computes everything below into `results/mission/`.

### 1.1 Mission
- One full sweep of an open floor (no obstacles) in lanes 1 m apart, at 0.10 m/s. Approach each can and stop **10 s** in front of it = a pickup (no claw).
- Surfaces: sim 9 / 36 / 100 m², real 36 m² (classroom). Cans: sim 0/1/5/10/20/50/100, 3 placements each; real 0/1/5.
- Success: **≥ 95 %** of cans picked over all runs, **≤ 1 false pickup** per run, within the **60 min** autonomy (D3).
- Max speed **0.15 m/s** (professor). Perception is sized at 0.15 (fewest frames per can), mission time at 0.10 (longest mission): both worst cases.

### 1.2 Robot → mission time (`results/mission/time.csv`, `time.png`)
T = X + N·Y. X = sweep + return home, Y = time per can (leave the lane, approach, stop 10 s, come back). Formulas in `mission.py`, all inputs estimates:

| Surface | X | Y | Max cans in 60 min |
|---|---|---|---|
| 9 m² | 3.0 min | 0.57 min | 99 |
| 36 m² | 8.7 min | 0.57 min | 89 |
| 100 m² | 21.4 min | 0.57 min | 67 |

X matches the team's hand estimates (3 / 9 / 22 min). Past "max cans" the battery runs out first: that's the intended break point of the sim matrix. The sim (TrashLocalisation #72–#75) checks this model; it can't check detector recall (rendered cans aren't our cans).

### 1.3 Perception requirements (`results/mission/requirements.csv`, `range.png`)
| Req | Requirement | Formula | Value (estimates) | Metric | Dimension (p.23) |
|---|---|---|---|---|---|
| R1 | Decide often enough | f ≥ v_max / d (D1) | **7.5 Hz** | sustained FPS, paced runs at R1 (`run.py --rate`) | real-time |
| R2 | Decide before the stop margin | p95 ≤ margin / v_max (D2) | **333 ms** | latency p95 / p99 **at the robot's rate** (a paced p95 can be far above flat-out) | real-time |
| R3 | Leave the Pi 4 for ROS + drivers | **to decide** after measuring ROS alone | | CPU % at R1 on the robot config | integration |
| R4 | Last the mission | autonomy = E_battery / (P_rest + P_perception at R1) ≥ 60 min | E_battery ≈ 20 Wh (**check the label**), P_rest **to measure** (TrashLocalisation #76) | W at R1 (meter, point B), minutes per config | energy |
| R5 | Pick ≥ 95 %, ≤ 1 false pickup per run | recall lower bound ≥ target (D5); FP per 1000 negatives × frames per run ≤ 1 | **to measure** | P, R with Wilson 95 % bounds, mAP, FP per 1000 negatives, **on the device output** (p.8, p.31) | quality |
| R6 | Still see the can at the stop | detected **and** valid depth down to 0.3 m (`stop_dist`) | OAK min depth, VFOV at camera height: **to check** (#5) | recall in the nearest distance bin | functional |
| R7 | See a can at the lane edge long enough | r ≥ hypot(k·v_max/f + y/tan(HFOV/2), y), y = w/2, k = 3 frames | **1.05 m at R1** (1.41 m at 1 Hz, 1.20 m at 2 Hz) | recall per distance bin, per input size | functional |
| R8 | Don't crash, don't drift | 60 min run, **paced at R1**, on the robot config | | crashes, p95 drift, throttling | stability (p.8) |
| R9 | Stay cool enough | 0–50 °C is a **datasheet limit**, we can't test it | | temperature + throttling at R1 | thermal |
| R10 | Cost per config | the three D12 configs: **to fill** from the spec sheets (#2, #3, #5) | | € per config | cost |

With the detector in the loop, **rate is the binding requirement**: at 7.5 Hz a 1.05 m sight distance is enough, and range only binds if a config can't reach R1. HFOV is the sim's 60° until #5 gives the real OAK's.

### 1.4 Model and dataset
- **Model:** must reach R1 and R2 on the robot config at its rate, and recall at R7's distance. Input size (320 vs 640) trades rate against range: it's the main factor to vary (§3).
- **Dataset** (`data/README.md`): distance bins from tape marks, robot camera height, classroom floor and light, ≥ 400 test can instances (D7), negatives (red objects, empty floor) for the false-pickup rate.

### 1.5 Read backwards
`python bench/mission.py` → `results/mission/configs.csv`: per robot config and variant, R1 / R2 pass or fail and autonomy in minutes, from `results/summary.csv`. Sight distance joins it once recall per distance exists (#58, #60).

## 2. Workload (p.12–13, p.24)
- **Models:** the D6 architectures fine-tuned on our dataset. COCO-pretrained weights are only the starting point. Vendor pre-compiled files (Hailo zoo `.hef`) are a **reference**, never a result about our models.
- **Weights change accuracy, and some of the speed.** The network's compute doesn't depend on the weights, but post-processing, Hailo's host-side NMS and HSV scale with the number of detections (`n_dets` in `frames.csv`). COCO frames hold many objects, ours one or two: COCO makes those stages look slower than they will be. The pipeline is built and debugged now with COCO weights (the "dry run", `results/raw/vm/`), then rerun on our frames (#64).
- **Accuracy set:** our test split (file list + checksums in `data/splits/`), with **negatives** (no can, red objects that aren't cans). Slices for robustness: low light, partly hidden (R5). Dry run: 500 fixed COCO val2017 images (`data/splits/coco-eval.txt`, seed 0).
- **Calibration set:** disjoint from test (p.13). Dry run: 200 other COCO images (`coco-calib.txt`).
- **Replayed frames (L1):** the same fixed list on every device (p.13). Dry run: 100 COCO images (`coco-bench.txt`). Then: frames captured with our OAK.
- **Batch 1, single stream** (the robot handles one frame at a time).
- **Pre-processing is part of the workload:** letterbox to a square, grey 114 padding, bilinear, RGB, [0, 1] (`edgetrash/preprocess.py`).

## 3. Variables (p.24)
| Fixed | Varied | Measured |
|---|---|---|
| OS image (D10), runtime versions (`pyproject.toml`), batch 1, frames, calibration set, power supply, cooling, governor = performance, room, cable/port | **architecture** (D6) · **precision** FP32 / FP16 / INT8 · **pruning** 0 % vs ~50 % MACs · **input size** 640 (main), 320 · **toolchain** · **device** | latency (per stage), FPS, power, energy / inference, peak RSS, load time, CPU %, temperature, throttling, accuracy, model size, % ops on the accelerator (from the compile logs, not a run: Hailo `hailortcli parse-hef` + its NMS on the CPU, OAK blob compile log) |

**Order (p.24):** one factor at a time on a reference config, then cross the factors that matter.

**Valid cells** (✓ = built in `models/`, ✗ = not possible, ? = to try):
| Toolchain → device | FP32 | FP16 | INT8 | Pruned | 320 |
|---|---|---|---|---|---|
| ONNX Runtime → Pi4 / Pi5 CPU | ✓ | ? (which ops have ARM fp16 kernels: to check) | ✓ static QDQ | ✓ | ✓ |
| LiteRT (TFLite) → Pi4 / Pi5 CPU | ✓ | ✗ (litert-torch has no FP16 mode, problems.md) | ✓ static int8 | ? | ? |
| TVM (untuned) → Pi4 / Pi5 CPU | ✓ | ✗ | ✗ | ? | ? |
| Hailo DFC → Pi5 + Hailo-8L | ✗ | ✗ | ✓ only | ✗ | ? |
| OpenVINO blob → OAK-D Pro VPU | ✗ | ✓ only (SSDLite: after swapping HardSigmoid, problems.md) | ✗ | ✗ | ? |

Hailo and OAK accept one precision each, so "precision" and "device" are partly confounded: say so in the report (p.35 "comparing different precisions without saying so").

**Hailo NMS runs on the Pi's CPU, not on the chip.** The zoo recipes we compile with say `nms_postprocess(..., engine=cpu)`: HailoRT does the NMS on the host, inside our `infer_ms` (p.19, p.35: no hidden CPU fallback). The `.hef` also drops boxes scoring under 0.2 (`nms_scores_th` in the manifest), so its mAP is compared with the FP32 reference **scored at 0.2 too** (`accuracy.py` reads it from the manifest; `analyze.py` matches the reference by min score). Checked per `.hef` on class day: `hailortcli parse-hef` output saved next to the results. Our `.hef` is optimization level 0, 64 calibration images: [ADR 0002](decisions/0002-hailo-calibration.md).

## 4. Metrics (p.7–9, p.25)
- **L1 pipeline latency** (`bench/run.py`): timer start = frame decoded in RAM, timer stop = detections in frame pixels after NMS. Three stages timed with `time.perf_counter`: pre-processing, inference (includes host↔accelerator transfer for Hailo/OAK, p.6, and Hailo's host-side NMS, §3), post-processing. No camera, so this is not end-to-end (p.9). **OAK replay uploads every frame over USB**, which the robot config "detector on the OAK" never does: its honest number is the live run (below).
- **L1 live** (`run.py --live`, to build: #62–#63): timer start = the camera's capture timestamp, same stop. The same start for the three robot configs (D12), so they compare (p.28: "time the transfer separately", p.36: "live camera for the sensor stage").
- **L2 end-to-end latency** (TrashLocalisation): image `header.stamp` → `cmd_vel` published, on the robot config, no sim time.
- **Percentiles:** p50, p95, p99 per run (p.34). Never the mean alone (p.35).
- **Throughput:** single stream, no overlap, so FPS = frames / steady time ≈ 1 / latency (p.9).
- **Energy / inference** = (P_active − P_idle) × T / N (p.25), with P from the meter (reference) and/or the Pi 5 PMIC.
- **Accuracy:** mAP@0.5:0.95 and mAP@0.5 with COCO tools (conf 0.001, max 300 detections). Precision / recall / F1 at the operating threshold (conf 0.25, IoU 0.5). **Drop** = reference FP32 ONNX − variant, in points (`bench/accuracy.py`, `bench/analyze.py`).
- **Others:** peak RSS, load time (file → ready), CPU % (mean, and busiest core), SoC temperature, clock, `vcgencmd get_throttled`.

## 5. Setup (p.26–28)
- **Power, point B (reference):** inline USB-C meter between supply and board (#6: model, sampling rate and log export **to check**). **Point D:** `vcgencmd pmic_read_adc` on the Pi 5 (board rails only: no USB devices, not the 5 V input). Check D against B (p.27). Pi 4 and OAK have no power sensor: meter only.
- **What is powered** is written in each run's notes: host only / host + Hailo / host + OAK.
- **Same for every run:** supply, cable, USB 3 port (blue) for the OAK, cooling (case/fan **to note** in `docs/hardware/`), room temperature written down.
- **Clocks:** CPU governor = performance (`setup/setup.sh` sets it, `bench/run.py` warns if it's not set).
- **Links:** USB speed (`lsusb -t`: OAK must be 5000M) and Hailo PCIe link (`lspci -vv`) recorded by `setup/setup.sh` (D8).
- **Isolation:** same OS image on both Pis (D10), no desktop session during runs, nothing else running.
- **No benchmark right after power-up** (p.28): idle baseline first.

## 6. Measure (p.29–30)
Per device: `python bench/sweep.py --config bench/configs/<device>.yaml`.
1. **Idle** ≥ 60 s, nothing running → P_idle.
2. Each variant in a **fresh process**: load (timed), **50 warm-up frames** (kept in the CSV, flagged, excluded from stats), then **≥ 60 s and ≥ 300 frames** steady. Every frame kept. Flat-out for latency / FPS, **and paced at R1** (`--rate`) for power, CPU and latency at the robot's load (p.36 "camera-paced").
3. **5 repetitions**, variants **interleaved** in a new random order each repetition (seed = rep), 10 s cool-down between runs (p.28, p.31).
4. Accuracy of each variant on its device: `python bench/accuracy.py --device <device> --variant <v> ...` (p.31 "verify outputs on target"). Hailo and OAK: every variant. CPU runtimes: the VM's result stands for the Pis **except for the shortlist** (the configs that pass R1/R2), re-measured on the Pi they'd run on: ARM and x86 kernels can differ, INT8 most.
5. Stability (R8): one **60 min** run of the chosen config, **paced at R1** (the robot's real load, D3): `python bench/run.py --config … --variant <v> --rate <R1> --duration-s 3600`. Kept out of the rep medians; `analyze.py` writes `results/stability.csv` (p95 first vs last 5 min, throttling).

## 7. Analyze (p.31, p.34)
`python bench/analyze.py` regenerates everything from `results/raw/`:
- Per config: **median over the 5 repetitions** of each run's p50 / p95 / p99, FPS, power (average and peak, p.7, p.25) and energy, with the **IQR** (p.31).
- **Quality gate** D4 applied in `results/accuracy.csv`; configs below it are flagged, not hidden.
- Figures: latency **CDF**, **box plots**, stage breakdown, **Pareto** front accuracy × latency (and × energy once measured).
- Abacus read backwards (p.22): `python bench/mission.py` (§1.5), from `results/summary.csv` (sight distance from `results/accuracy.csv` once #60 is in).

## 8. Report (p.35, p.37)
Repository = the reproducibility package: code, configs, raw logs, one command per step (README). Every `meta.json` records commit, command, OS, kernel, board, governor, runtime versions and the model's manifest entry (checksum + the command that built it). Threats to validity go in the report: replayed frames vs camera (OAK replay adds a USB upload), VM dry run ≠ device results, confounded precision/device on Hailo/OAK, COCO vs our data (object count changes post-processing time), sim mission ≠ real detector recall.

---

## Feedback on the team draft (26/11) and what changed
Good instincts: it already covers the p.23 dimensions (real-time, energy, thermal, cost, quality, robustness). Three structural fixes:
1. The draft mixed **requirements** (step 1), **variables** (step 3, e.g. colour vs grayscale) and **metrics** (step 4). They are now split into the 8 steps (p.21).
2. "P95" was used everywhere. P95 is a **latency percentile** (p.34). Precision and recall are not percentiles: they're measured once per config on the test set.
3. Numbers are **derived from the robot** instead of picked (p.23: "requirements define the axes").

| Draft row | Feedback | Now |
|---|---|---|
| Sampling 20–40 fps | Not derived, may fail the Pi 4 for no reason | R1: f ≥ v / d (D1) |
| Latency < 500 ms, P95 | Good: total latency with p95. But 500 ms = 11 cm at 0.22 m/s | R2 from the stop margin (D2). Timestamps defined (step 4). p50/p95/p99 |
| Consumption ≥ 1 h | Good idea, needs converting to watts | R4: battery Wh ÷ 1 h − robot draw → perception budget in W |
| Precision ≥ 95 %, Recall ≥ 95 % | "P95" doesn't apply. 95 % may be unrealistic | R5 + D4/D5: P/R/F1 at a fixed threshold, mAP, on the device output, gate vs FP32 |
| "Few true labels → precision high" | Right instinct: class imbalance | Negatives in the test set, F1 |
| Cost < 1000 € total | Total cost doesn't compare configs | R10: cost per config |
| Ambient 0–50 °C | We can't test that range | R9: datasheet limit + measured temperature/throttling |
| Min detection distance > 10 cm | Good, linked to FOV + depth min range | R6, OAK spec sheet check |
| Max detection distance | Good | R7: recall vs distance, depends on input size |
| Time to crash | Good: p.8 "stability" | R8 |
| Colour vs grayscale | A variable, not a requirement | D9, optional varied factor |
| Robustness (light, occlusion, football, rain) | Good idea, too wide | Test-set slices (low light, partly hidden). Rain: out of scope (indoor) |
| Model factors table | Good: matches p.24 | Step 3 |

**Missing in the draft vs the slides, now in:** throughput vs latency (p.9), dropped frames (p.8; single stream drops none, revisit for L2), peak memory and load time (p.7), model size (p.5), % ops on the accelerator (p.7, fallback pitfall p.19), idle power (p.30), fixed/varied/measured split (p.24).
