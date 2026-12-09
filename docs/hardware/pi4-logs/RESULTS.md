# Raspberry Pi 4B: test results (2026-12-09)

**Bottom line:** the power supply is fine (5.48 W under full load, never below 5.12 V), but with passive heatsinks only the Pi throttles after **3 min 41 s** of sustained full load (84.2 °C, clock down to 1580 MHz). A fan is needed before benchmarking long runs.

## Setup
| Item | Value |
| --- | --- |
| Board | Raspberry Pi 4 Model B Rev 1.5 (`c03115`, 4 GB), Raspberry Pi OS Trixie 64-bit, kernel 6.18.60 |
| PSU | Official Raspberry Pi 15.3 W USB-C, KSA-15E-051300HE, 5.1 V 3.0 A |
| Cooling | Passive finned heatsinks on the SoC and other chips, no fan |
| Powered | Pi only, nothing on USB, accessed over ssh (disconnected during runs) |
| Power meter | JT-TC66C inline at the USB-C input, logged at 1 Hz over BLE with rd-usb v1.24.2 |
| Thermal log | `vcgencmd measure_temp`, `measure_clock arm`, `get_throttled` every 2 s |
| Governor | `ondemand` (setup.sh not run yet) |

## Run 2: `stress-ng --cpu 4 --cpu-method matrixprod` (reference run)
Phases (Pi clock): idle 10:30:38–10:32:38 · load 10:32:38–10:42:38 · cooldown 10:42:38–10:43:38.

| Phase | P mean / max | V mean / min | I mean / max | Energy | Temp min / max / mean | ARM clock | `get_throttled` seen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Idle (2 min) | 1.70 / 2.27 W | 5.228 / 5.215 V | 0.33 / 0.44 A | 56 mWh | 38.4 / 39.9 / 39.3 °C | 600–1800 MHz | 0x0 |
| Load (10 min) | **5.48 / 5.96 W** | 5.136 / 5.124 V | 1.07 / 1.16 A | 911 mWh | 41.8 / **84.2** / 78.1 °C | **1580**–1800 MHz | 0x0, 0x80000, 0x80008, 0xe0000, 0xe0008 |
| Cooldown (1 min) | 1.93 / 5.42 W | 5.221 / 5.138 V | 0.37 / 1.06 A | 31 mWh | 60.3 / 83.2 / 66.8 °C | 600–1800 MHz | 0xe0000, 0xe0008 |

- Soft temperature limit (80 °C, bit 0x80000) reached after 3 min 41 s of load; clock starts dropping ~14 s later.
- Clock below 1750 MHz ~40 % of the load phase; last 2 min: 1698 MHz mean at 83.1 °C (no steady state at 1800 MHz).
- Final `get_throttled` = `0xe0000`: soft limit, capped and throttled occurred; **no under-voltage** bit.
- stress-ng: 63 273 bogo ops in 600 s = **105.4 bogo ops/s** (reference for a cooling change).

## Run 1: 4 × `yes > /dev/null` (lighter integer load, no power log)
Phases: idle 09:58:17–10:00:17 · load 10:00:17–10:10:17 · cooldown 10:10:17–10:11:17.

| Phase | Temp min / max / mean | ARM clock | `get_throttled` |
| --- | --- | --- | --- |
| Idle | 37.0 / 38.9 / 37.8 °C | 600–1800 MHz | 0x0 |
| Load | 41.8 / 72.0 / 65.8 °C | 1800 MHz throughout | 0x0 |
| Cooldown | 52.5 / 69.6 / 58.4 °C | 600–1800 MHz | 0x0 |

The load type matters: the same 10 min at 100 % CPU gave 72 °C with `yes` and 84 °C + throttling with matrixprod. Inference (NEON-heavy) is likely closer to matrixprod, so benchmark runs must log clock and `get_throttled` (`bench/monitor.py` does).

## Next
- Fit a fan, re-run the same stress-ng test, compare throttling and 105.4 bogo ops/s.
- Run `setup/setup.sh --config pi4-cpu` on the Pi (sets governor `performance`), then the smoke test and an inference power phase.

## Files (`docs/hardware/pi4-logs/`)
| File | Content |
| --- | --- |
| `pi4-facts.txt` | board, OS, CPU, RAM, USB/PCIe, sensors at idle |
| `pi4-power-phases.txt`, `pi4-thermal.csv`, `power-test.log` | run 1 (`yes`) |
| `pi4-power-phases-stress.txt`, `pi4-thermal-stress.csv`, `power-test-stress.log` | run 2 (stress-ng) |
| `pi4-power-stress-tc66c.csv` | run 2, TC66C export from rd-usb (1 Hz, `Unix time` column) |
