"""Mission -> requirements (docs/protocol.md §1; Benchmarking p.22-23: requirements define the abacus axes).

    python bench/mission.py

Reads bench/mission.yaml (every input with its source and status). Writes results/mission/:
time.csv (per surface: sweep time X, time per can Y, max cans before the autonomy limit, mission time per can count)
and time.png (mission time vs cans, one line per surface, with the autonomy limit).
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from analyze import INK, MUTED, SERIES, plt, title

from meta import REPO

OUT = REPO / "results" / "mission"
STATUS = "Estimates from bench/mission.yaml (team draft 02/12), not measurements"


def load(path: Path = REPO / "bench" / "mission.yaml") -> dict:
    """{name: value} for every input. Sections are only for reading the file: names are unique."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: entry["value"] for section in raw.values() for name, entry in section.items()}


def sweep_min(area_m2: float, m: dict) -> float:
    """X: sweep a square floor in lanes lane_width apart, then drive back to the start."""
    side, w = math.sqrt(area_m2), m["lane_width"]
    lanes = math.ceil(side / w)
    drive = lanes * side + (lanes - 1) * w  # the lanes + the short shifts between them
    end_y = 0 if lanes % 2 == 0 else side  # an odd number of lanes ends on the far side
    home = math.hypot((lanes - 1) * w, end_y)
    turns = (lanes - 1) * math.pi + math.pi  # two 90° turns per lane change, then about-turn to go home
    return ((drive + home) / m["v_sweep"] + turns / m["turn_rate"]) / 60


def per_can_min(m: dict) -> float:
    """Y: leave the lane, drive to the can, stop (= pickup), drive back to the lane point."""
    return (2 * m["approach_m"] / m["v_sweep"] + m["turn_per_can_rad"] / m["turn_rate"] + m["pickup_s"]) / 60


def time_table(m: dict) -> pd.DataFrame:
    y = per_can_min(m)
    rows = []
    for area in m["surfaces_m2"]:
        x = sweep_min(area, m)
        row = {"surface_m2": area, "sweep_min": x, "per_can_min": y, "max_cans": max(0, math.floor((m["autonomy_min"] - x) / y))}
        rows.append(row | {f"t_{n}_cans_min": x + n * y for n in m["cans"]})
    return pd.DataFrame(rows)


def fig_time(table: pd.DataFrame, m: dict):
    """Mission time vs cans: lines (time is linear in N), dots at the can counts we run in sim."""
    fig, ax = plt.subplots(figsize=(7, 4))
    n = np.array([0, max(m["cans"])])
    for color, r in zip(SERIES, table.itertuples(), strict=False):
        ax.plot(n, r.sweep_min + n * r.per_can_min, color=color, label=f"{r.surface_m2:g} m²")
        counts = np.array(m["cans"])
        ax.scatter(counts, r.sweep_min + counts * r.per_can_min, s=30, color=color, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(
            f"{r.surface_m2:g} m²", (n[-1], r.sweep_min + n[-1] * r.per_can_min), xytext=(6, -3), textcoords="offset points", color=INK
        )
    ax.axhline(m["autonomy_min"], color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"autonomy {m['autonomy_min']:g} min", (0, m["autonomy_min"]), xytext=(2, 4), textcoords="offset points", color=MUTED)
    ax.set(xlabel="cans on the floor", ylabel="mission time (min)", ylim=(0, None))
    ax.set_xlim(right=max(m["cans"]) * 1.12)  # room for the line labels
    title(ax, "Mission time = sweep + cans × time per can", STATUS)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "time.png")
    plt.close(fig)


def main():
    m = load()
    OUT.mkdir(parents=True, exist_ok=True)
    table = time_table(m)
    table.to_csv(OUT / "time.csv", index=False, float_format="%.2f")
    fig_time(table, m)
    print(table[["surface_m2", "sweep_min", "per_can_min", "max_cans"]].to_string(index=False, float_format="%.1f"))
    print(f"-> {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
