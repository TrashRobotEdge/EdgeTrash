"""
Télémétrie interne de l'OAK-D Pro : ce module réexporte FIELDS et snapshot depuis
edgetrash/backends/oak_telemetry.py (la même lecture sert au benchmark, bench/run.py),
chargé par son chemin pour que tools/oak/ marche sans installer edgetrash.

Ce que la caméra expose, et ce qu'elle n'expose pas (fréquence d'horloge) : voir ce fichier
et tools/oak/README.md.
"""

import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[2] / "edgetrash" / "backends" / "oak_telemetry.py"
_spec = importlib.util.spec_from_file_location("oak_telemetry", _path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

FIELDS, snapshot = _mod.FIELDS, _mod.snapshot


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
