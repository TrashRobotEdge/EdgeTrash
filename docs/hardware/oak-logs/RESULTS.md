# OAK-D Pro: telemetry, thermal and latency checks (2026-12-16)

**Bottom line:** the camera's own sensors give temperature, LEON CPU load and memory, but **no clock frequency**. Under the robot's workload (RGB + stereo + spatial yolov6-nano) the chip stays cool (≤ 50 °C after 1 min) and uses 45 of 333 MiB of DDR. The real problem was **latency: 331 ms by default, 70–73 ms once the cameras run below the network's rate** (`--fps 20` or 15): frames were queuing, not the network being slow ([problems.md](../../problems.md), 2026-12-16).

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

## Next
- Full thermal run from a cool camera: `python tools/oak/oak_thermal.py --fps 20` (120 s idle, 600 s load, 60 s cooldown), then the same with `--ir` on the Y adapter. Note the ambient temperature.
- Robot setting: **18–20 fps** (20 is close to the network's ~21 fps max: a heavier can model or a hot chip could bring the queue back). Re-measure the network's max fps with the can model.
- Same runs with the camera on the Pi (the robot's host), and log the camera telemetry inside `bench/` runs (`bench/monitor.py` only logs the host today).

## Files (`docs/hardware/oak-logs/`)
| File | Content |
| --- | --- |
| `oak-facts.txt` | `tools/oak/oak_facts.py`: identity, sensors, FOV, baseline, IR, IMU, idle telemetry |
| `oak-thermal-*.csv` | `tools/oak/oak_thermal.py`: one row per second, columns described in the script's docstring |
