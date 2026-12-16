"""OAK-D Pro (RVC2 / Myriad X) telemetry, read by DepthAI v3 from the camera itself.

Only depends on depthai, so tools/oak/ loads it by path and runs without edgetrash installed.
The firmware updates these values once per second by default (Device.setSystemInformationLoggingRate):
- chip temperature, 4 sensors + average (°C): css = LEON CSS CPU, mss = media (LEON MSS, ISP),
  upa = SHAVE array (the network), dss = DDR
- load of the two LEON CPUs (%): CSS (USB/XLink, IMU, 3A), MSS (scheduling, SHAVE)
- memory (MiB): DDR (LPDDR4: 333 MiB visible of 512 MB with DepthAI 3.12, the firmware keeps the rest),
  CMX (2.5 MiB on-chip SRAM), heaps of both LEONs

Not exposed: clock frequency (LEON or SHAVE) and any throttling flag. RVC2 runs up to 105 °C, then the
device shuts down. A slowdown would only show as latency / fps drifting over time.
Measured 2026-12-16: docs/hardware/oak-logs/RESULTS.md.
"""

import depthai as dai

MIB = 1024 * 1024

FIELDS = [
    "temp_avg_c",
    "temp_css_c",
    "temp_mss_c",
    "temp_upa_c",
    "temp_dss_c",
    "cpu_css_pct",
    "cpu_mss_pct",
    "ddr_used_mib",
    "ddr_total_mib",
    "cmx_used_mib",
    "cmx_total_mib",
    "heap_css_used_mib",
    "heap_css_total_mib",
    "heap_mss_used_mib",
    "heap_mss_total_mib",
]


def snapshot(device: dai.Device) -> dict:
    """One reading of every value above, rounded."""
    t = device.getChipTemperature()
    ddr, cmx = device.getDdrMemoryUsage(), device.getCmxMemoryUsage()
    css_heap, mss_heap = device.getLeonCssHeapUsage(), device.getLeonMssHeapUsage()
    values = [
        t.average,
        t.css,
        t.mss,
        t.upa,
        t.dss,
        device.getLeonCssCpuUsage().average * 100,
        device.getLeonMssCpuUsage().average * 100,
        ddr.used / MIB,
        ddr.total / MIB,
        cmx.used / MIB,
        cmx.total / MIB,
        css_heap.used / MIB,
        css_heap.total / MIB,
        mss_heap.used / MIB,
        mss_heap.total / MIB,
    ]
    return {k: round(v, 3) for k, v in zip(FIELDS, values, strict=True)}
