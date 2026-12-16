"""
Télémétrie interne de l'OAK-D Pro (RVC2 / Myriad X), lue par DepthAI v3 sur la caméra elle-même.

Ce que la caméra expose (mis à jour par le firmware 1 fois par seconde par défaut,
Device.setSystemInformationLoggingRate) :
- Température de la puce, 4 capteurs + moyenne (°C) :
    css = sous-système CPU (LEON CSS), mss = sous-système média (LEON MSS, ISP),
    upa = bloc des SHAVE (calcul NN), dss = sous-système DDR (RAM)
- Charge des 2 processeurs LEON (%) : CSS (USB/XLink, IMU, 3A) et MSS (ordonnancement, SHAVE)
- Mémoire (MiB) : DDR (RAM LPDDR4, 333 MiB visibles sur 512 Mo avec DepthAI 3.12 : le firmware se réserve le reste),
  CMX (SRAM interne 2,5 MiB), tas des 2 LEON

Ce qu'elle n'expose PAS : la fréquence d'horloge (ni des LEON ni des SHAVE), ni un drapeau
de throttling. Sur RVC2 la puce tourne en continu jusqu'à 105 °C puis la caméra s'éteint.
Pour voir un éventuel ralentissement, on suit la latence et les FPS du réseau dans le temps
(oak_thermal.py).
"""

import depthai as dai

MIB = 1024 * 1024

# Colonnes du CSV, dans l'ordre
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
    """Une lecture de toute la télémétrie de la caméra (valeurs arrondies)."""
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


def describe(s: dict) -> str:
    """Résumé lisible d'une lecture, pour le terminal."""
    return (
        f"Température : moy {s['temp_avg_c']:.1f} °C (css {s['temp_css_c']:.1f}, mss {s['temp_mss_c']:.1f}, "
        f"upa {s['temp_upa_c']:.1f}, dss {s['temp_dss_c']:.1f})\n"
        f"CPU LEON    : CSS {s['cpu_css_pct']:.1f} %, MSS {s['cpu_mss_pct']:.1f} %\n"
        f"DDR         : {s['ddr_used_mib']:.1f} / {s['ddr_total_mib']:.1f} MiB\n"
        f"CMX         : {s['cmx_used_mib']:.2f} / {s['cmx_total_mib']:.2f} MiB\n"
        f"Tas LEON    : CSS {s['heap_css_used_mib']:.1f} / {s['heap_css_total_mib']:.1f} MiB, "
        f"MSS {s['heap_mss_used_mib']:.1f} / {s['heap_mss_total_mib']:.1f} MiB"
    )
