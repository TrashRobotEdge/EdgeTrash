# OAK-D Pro: telemetry, thermal and latency checks (2026-12-16)

**Bottom line:** the camera's own sensors give temperature, LEON CPU load and memory, but **no clock frequency**. Under the robot's workload (RGB + stereo + spatial yolov6-nano) the chip stays cool (≤ 50 °C after 1 min) and uses 45 of 333 MiB of DDR. The real problem was **latency: 331 ms by default, 70–73 ms once the cameras run below the network's rate** (`--fps 20` or 15): frames were queuing, not the network being slow ([problems.md](../../problems.md), 2026-12-16).

**Live benchmark of our two models** ([below](#live-benchmark-the-camera-alone-benchliveoakpy-2026-12-16)): ssdlite 320 runs at 15 fps in 95 ms, yolov8n 640 tops out at 8.6 fps and answers in 153 ms at 5 fps; past each model's knee a faster camera only adds latency.

## Setup
| Item | Value |
| --- | --- |
| Camera | OAK-D Pro **AF** (not W), `OAK-D-PRO-AF`, board DM9098 rev R8M2E8, MxID `14442C10F14DDCD600` ([`oak-facts.txt`](oak-facts.txt)) |
| Host | MacBook Pro M1 Max, macOS (Darwin 27.2.0), Python 3.13.7, DepthAI 3.12.2. **Not the robot's host**: latency includes USB to the Mac |
| Link | USB `SUPER` (USB 3, 5 Gbit/s), camera powered by the Mac's USB-C port only (no Y adapter) |
| IR | Dot projector and flood LED **off** in every run (driver LM3644 detected) |
| Cooling / ambient | Stock enclosure, indoor room; ambient temperature **not measured** |
| Workload (load phase) | `tools/oak/oak_thermal.py`: RGB `CAM_A` + stereo 640x400 (subpixel, LR check, aligned to RGB) + `SpatialDetectionNetwork` yolov6-nano (Hub, RVC2 superblob) on **7 SHAVE** |
| Logging | One row per second from the camera's telemetry (`tools/oak/telemetry.py`), NN latency = host receive time − frame capture timestamp (`dai.Clock`) |

## Camera facts (from `oak_facts.py`)
| Item | Value |
| --- | --- |
| Sensors | `CAM_A` IMX378 4056x3040 autofocus · `CAM_B`/`CAM_C` OV9282 1280x800 |
| HFOV (spec / from calibration) | RGB 68.8° / 63.8° · mono 71.9° / 77.8° (left), 77.3° (right) |
| Stereo baseline (spec / calibration) | 7.50 cm / 7.53 cm |
| IMU | BNO086, firmware 3.9.9 |
| DDR visible to pipelines | **333.0 MiB** of the RVC2's 512 MB (firmware keeps the rest) |
| CMX | 2.50 MiB, 2.04 used with no pipeline, **2.48 used under load** (why the network gets 7 SHAVE, not 8) |
| Idle (no pipeline, 10 s) | 30.2–31.3 °C, LEON CSS 0.7 %, MSS 0.1 % |

## What the camera exposes
| Quantity | Available | DepthAI v3 call |
| --- | --- | --- |
| Temperature | yes, 4 sensors + average: `css` (LEON CSS), `mss` (media/ISP), `upa` (SHAVE array), `dss` (DDR) | `getChipTemperature()` |
| CPU load | yes, both LEON cores | `getLeonCssCpuUsage()`, `getLeonMssCpuUsage()` |
| Memory | yes: DDR, CMX, both LEON heaps | `getDdrMemoryUsage()`, `getCmxMemoryUsage()`, `getLeon{Css,Mss}HeapUsage()` |
| Clock frequency, throttling flag | **no** (RVC2 runs up to 105 °C, then the device shuts down) | proxy: NN fps and latency over time |

## Runs (load phase = 60 s each)
Rows 2–5 ran back to back with 5 s idle/cooldown, so each started warmer than the last: their temperatures are **not** comparable with each other, only their latencies are.

| CSV | Camera fps | NN queue | NN fps | NN latency p50 (min–max of 1 s p50) | Worst frame | LEON CSS / MSS | Temp start → max (avg) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `oak-thermal-20261216T090436.csv` (idle 30 s, cooldown 30 s) | default (~30) | default | 21.2 | **336.5 ms** (326.9–353.8) | 378 ms | 39.7 / 43.3 % | 34.3 → 42.8 °C |
| `oak-thermal-20261216T091239.csv` | default (~30) | default | 21.3 | **332.4 ms** (326.6–352.6) | 391 ms | 40.2 / 42.5 % | 37.5 → 46.1 °C |
| `oak-thermal-20261216T091400.csv` | 20 | default | 19.9 | **73.4 ms** (71.4–80.3) | 88 ms | 29.9 / 33.0 % | 40.6 → 47.5 °C |
| `oak-thermal-20261216T091520.csv` | 15 | default | 15.0 | **69.7 ms** (66.9–72.4) | 79 ms | 22.1 / 23.4 % | 42.4 → 47.7 °C |
| `oak-thermal-20261216T091640.csv` | 15 | 1 | 15.0 | **71.4 ms** (67.5–83.3) | 109 ms | 22.0 / 23.8 % | 43.5 → 48.6 °C |

- DDR under load: 45.1 MiB in every run (13.5 % of the 333 MiB). Max SHAVE-array temperature (`upa`): 50.0 °C.
- Latency p50 per 1 s window is the median over the frames received in that second; the table averages those medians (first second dropped).

## Findings
1. **Default settings = 4.5× the latency.** The cameras run at ~30 fps, the network tops out at ~21 fps: the extra frames wait in queues and are ~0.33 s old when processed. Throughput is the same (21 fps), only the age of each result changes.
2. **Below the network's rate, latency drops to ~70 ms** and barely moves between 20 and 15 fps: ~70 ms is the pipeline's real sensor-to-host latency on this host (capture, ISP, stereo, NN, USB).
3. **`--nn-queue 1` adds nothing** once the camera rate is below the network's (71.4 vs 69.7 ms), and its worst frame was higher (109 ms).
4. **Fewer camera frames also halve the LEON load** (CSS 40 → 22 %, MSS 43 → 23 %).
5. **Thermal: no problem seen in 1 min** (≤ 48.6 °C average, 50 °C on the SHAVE array). The 10 min run is still to do.

## Live benchmark: the camera alone (`bench/live_oak.py`, 2026-12-16)
Our two OAK `.blob` files (the replay benchmark's, `models/manifest.yaml`) on live camera frames, next to RGB + stereo (the robot's workload), host = the same Mac, decode only. Camera rate as a variable: 5, 10, 15, 20 fps × 3 reps, interleaved, 30 s cool-down, 60 s idle first. Network input queue of 1 (always the newest frame). Raw logs `results/raw/oak-live/`, table `results/summary.csv` (device `oak-live`), figure `results/figures/rate_oak-live.png`.

Scene: fixed indoor scene with a water bottle at ~1 m, camera not moved during the campaign. **To fill:** exact objects, camera orientation, lighting.

| Model | Camera fps | Through the network (fps) | Latency p50 / p95 (ms) | p95 IQR over reps | of which camera → host / host decode (ms) | LEON CSS / MSS | Max temp avg / SHAVE (°C) | DDR peak (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ssdlite 320 | 5 | 5.0 | 92.5 / 97.5 | 1.4 | 82.4 / 9.8 | 9 / 10 % | 51.3 / 52.5 | 49.3 |
| ssdlite 320 | 10 | 10.0 | 92.5 / 97.3 | 0.7 | 82.2 / 9.9 | 17 / 21 % | 52.1 / 53.8 | 49.3 |
| ssdlite 320 | **15** | **15.0** | **94.7 / 100.2** | 1.6 | 86.6 / 8.4 | 27 / 32 % | 52.7 / 54.0 | 49.3 |
| ssdlite 320 | 20 | 15.4 | 128.5 / 150.2 | 1.1 | 118.7 / 8.7 | 37 / 43 % | 53.8 / 54.9 | 49.3 |
| yolov8n 640 | **5** | **5.0** | **153.1 / 157.6** | 1.2 | 142.1 / 10.7 | 9 / 9 % | 52.7 / 54.2 | 55.4 |
| yolov8n 640 | 10 | 8.6 | 204.0 / 252.8 | 1.0 | 196.1 / 9.3 | 19 / 19 % | 54.0 / 55.7 | 55.4 |
| yolov8n 640 | 15 | 8.2 | 197.0 / 231.6 | 0.8 | 189.7 / 9.7 | 27 / 25 % | 54.7 / 56.2 | 55.4 |
| yolov8n 640 | 20 | 7.8 | 196.0 / 227.2 | 1.7 | 186.1 / 9.7 | 36 / 32 % | 53.8 / 55.7 | 55.4 |

Idle (camera booted, no pipeline, 60 s): 37.5–40.1 °C, LEON CSS 2 %. Cold start (device boot + blob upload + first result): 3.2–3.3 s for both. CMX 2.48 / 2.50 MiB in every run.

### Findings
1. **Each model has a knee.** ssdlite 320 follows the camera up to 15 fps at a flat ~93–95 ms; at 20 fps it saturates (15.4 fps) and latency jumps to 128 ms. yolov8n 640 never exceeds 8.6 fps: at 5 fps 153 ms, from 10 fps ~200 ms with a p95 up to 253 ms.
2. **Past the knee, a faster camera makes things worse:** yolov8n's throughput drops from 8.6 to 7.8 fps between 10 and 20 fps. The camera's own work (ISP, stereo) grows with its rate and competes with the network for the chip.
3. **The LEON load follows the camera rate, not the model** (~9 % at 5 fps, ~37 % at 20 fps for both): it is the cost of moving frames, not of the network.
4. **Repeatable:** p95 IQR over the 3 reps ≤ 1.7 ms in every cell.
5. **Speed vs accuracy:** ssdlite 320 at 15 fps answers in 95 ms, yolov8n 640 at 5 fps in 153 ms (3× fewer frames), but yolov8n detects much better (mAP@0.5:0.95 0.396 vs 0.210 for the FP32 references on the VM, `results/accuracy.csv`; the OAK files' own accuracy is still to measure). The mission requirements (R1 rate, R2 latency, `bench/mission.py`) decide.

### Limits
- Live frames, not the fixed COCO list: no accuracy here, and not comparable frame for frame with the other devices (that is the replay benchmark's job).
- The camera letterboxes in black, edgetrash in grey (114): no effect on speed, a small one on detections.
- Host = Mac: the host decode (8–11 ms) would be slower on the Pi 4. The camera → host part is the camera's.
- Temperatures rose ~10 °C over the 45 min campaign; the interleaved order spreads it over every cell.

## Replay benchmark on COCO (`bench/sweep.py` + `bench/accuracy.py`, device `oak`, 2026-12-16)
The protocol's L1 benchmark, same as every other device: the 100 COCO bench frames sent from the host over USB, inference on the camera's VPU, 5 reps; accuracy on the 500 COCO eval images from the camera's own output. Host = the Mac (pre/post-processing on its CPU: compare the `infer` stage with other devices, not the total, until the Pi 4 runs it). First run of the OAK backend on a real camera (#41).

| Model | Latency p50 / p95 (ms) | fps | pre / infer / post (ms) | mAP@0.5:0.95 (FP32 ref on the VM) | Drop vs FP32 | Gate (≤ 1 pt) | OAK max temp / LEON CSS / DDR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| yolov8n 640 FP16 | 136.2 / 139.4 | 7.4 | 1.4 / 132.0 / 2.7 | **0.396** (0.396) | −0.01 pt | ✓ | 47.0 °C / 3.9 % / 36.6 MiB |
| ssdlite 320 FP16 | 65.2 / 68.6 | 15.4 | 0.5 / 59.7 / 4.8 | **0.130** (0.210) | **8.0 pts** | ✗ | 45.4 °C / 4.0 % / 28.0 MiB |

- **yolov8n's FP16 blob is as accurate as FP32** (0.3961 vs 0.3960, recall 0.500 vs 0.503).
- **ssdlite's FP16 blob loses 8 points** (recall 0.174 vs 0.252): open problem, [problems.md](../../problems.md) 2026-12-16.
- Replay vs live: replay is faster (65 vs 93 ms for ssdlite) because no camera capture, ISP or stereo runs; but it adds a USB upload per frame the robot never does. LEON CSS 4 % here vs 9–37 % live: moving camera frames is what loads the LEONs.

## Next
- Full thermal run from a cool camera: `python tools/oak/oak_thermal.py --fps 20` (120 s idle, 600 s load, 60 s cooldown), then the same with `--ir` on the Y adapter. Note the ambient temperature.
- Robot setting: **18–20 fps** (20 is close to the network's ~21 fps max: a heavier can model or a hot chip could bring the queue back). Re-measure the network's max fps with the can model.
- Find why ssdlite's FP16 blob loses 8 mAP points: compare its raw outputs with the FP32 ONNX on the same frames.
- Replay benchmark with the Pi 4 as host, so the total latency is the robot's.
- Same live runs with the Pi 4 as host (the robot's), to see the host decode cost.

## Files (`docs/hardware/oak-logs/`)
| File | Content |
| --- | --- |
| `oak-facts.txt` | `tools/oak/oak_facts.py`: identity, sensors, FOV, baseline, IR, IMU, idle telemetry |
| `oak-thermal-*.csv` | `tools/oak/oak_thermal.py`: one row per second, columns described in the script's docstring |
