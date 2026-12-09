"""Mission -> requirements (docs/protocol.md §1; Benchmarking p.22-23: requirements define the abacus axes).

    python bench/mission.py               # robot configs checked on their own device's results
    python bench/mission.py --device vm   # dry run: every config read from the VM's results (code check only)

Reads bench/mission.yaml (every input with its source and status). Writes results/mission/:
- time.csv, time.png: per surface, sweep time X, time per can Y, max cans before the autonomy limit, mission time per can count
- requirements.csv: what the detector must do (R1 rate, R2 latency, R7 sight distance), each with its formula
- range.png: sight distance needed vs detector rate, the abacus a config is read against (p.22)
- configs.csv: the abacus read backwards: per robot config and variant, R1 / R2 pass or fail and autonomy minutes,
  from results/summary.csv (run analyze.py first). Sight distance waits for recall per distance (#58).
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analyze import INK, MUTED, SERIES, plt, title
from meta import REPO

OUT = REPO / "results" / "mission"
R1, R2 = "R1 decision rate", "R2 latency p95"  # row names in requirements.csv
MISSION = REPO / "bench" / "mission.yaml"


def read_mission(path: Path = MISSION) -> tuple[dict, dict]:
    """(inputs, robot_configs) of mission.yaml. inputs = {name: {value, source, status}}: sections are only
    for reading the file, names are unique. robot_configs = {robot config: path of its device config}."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    inputs = {name: entry for key, section in raw.items() if key != "robot_configs" for name, entry in section.items()}
    return inputs, raw["robot_configs"]


def robot_devices(config_paths: dict) -> dict:
    """{robot config: (device, candidate variants)} from the device configs it points at."""
    out = {}
    for name, cfg_path in config_paths.items():
        cfg = yaml.safe_load((REPO / cfg_path).read_text(encoding="utf-8"))
        out[name] = (cfg["device"], cfg["variants"])
    return out


def inputs_note(inputs: dict) -> str:
    """Figure subtitle: how many inputs are decided, estimates or still to measure."""
    statuses = [entry["status"] for entry in inputs.values()]
    counts = ", ".join(f"{statuses.count(s)} {s}" for s in ("decided", "estimate", "to measure") if s in statuses)
    return f"Inputs: {counts} ({MISSION.relative_to(REPO)})"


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


def in_view_m(r: float, m: dict) -> float:
    """How far the robot drives while a can at the lane edge (y = w/2 to the side) is in view, if the detector
    sees up to r metres: from where it enters the range (forward sqrt(r² - y²)) to where it leaves the
    side of the field of view (forward y / tan(HFOV/2))."""
    y, half_fov = m["lane_width"] / 2, math.radians(m["hfov_deg"]) / 2
    return max(0.0, math.sqrt(max(r**2 - y**2, 0.0)) - y / math.tan(half_fov))


def range_needed_m(f_hz: float, m: dict) -> float:
    """R7: range so that an edge can stays in view for frames_in_view decisions at v_max (inverse of in_view_m)."""
    y, half_fov = m["lane_width"] / 2, math.radians(m["hfov_deg"]) / 2
    forward = m["frames_in_view"] * m["v_max"] / f_hz + y / math.tan(half_fov)
    return math.hypot(forward, y)


def requirements(m: dict) -> pd.DataFrame:
    r1 = m["v_max"] / m["decision_step_m"]  # at most decision_step_m driven between two decisions
    rows = [
        (R1, r1, "Hz", "v_max / decision_step"),
        (R2, 1000 * m["stop_margin_m"] / m["v_max"], "ms", "stop_margin / v_max"),
        ("R7 sight distance at R1", range_needed_m(r1, m), "m", "hypot(k v_max / f + y / tan(HFOV/2), y), y = w/2"),
    ]
    rows += [(f"R7 sight distance at {f:g} Hz", range_needed_m(f, m), "m", "same, other rates") for f in (1, 2, 5)]
    return pd.DataFrame(rows, columns=["requirement", "value", "unit", "formula"])


def requirement(req: pd.DataFrame, name: str) -> float:
    return float(req.loc[req.requirement == name, "value"].iloc[0])


def fig_range(m: dict, r1: float, inputs_note: str):
    """The abacus: a config (its rate, its measured range) must sit right of R1 and above the curve."""
    f = np.linspace(0.5, 15, 200)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(f, [range_needed_m(x, m) for x in f], color=SERIES[0])
    ax.axvline(r1, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate(f"R1: f ≥ {r1:g} Hz", (r1, ax.get_ylim()[1]), xytext=(4, -12), textcoords="offset points", color=MUTED)
    ax.set(xlabel="detector rate (Hz)", ylabel="sight distance needed (m)")
    note = f"edge can seen {m['frames_in_view']}× at {m['v_max']} m/s, {m['hfov_deg']}° HFOV, {m['lane_width']} m lanes"
    title(ax, "Sight distance needed vs detector rate", f"{note}. {inputs_note}")
    fig.tight_layout()
    fig.savefig(OUT / "range.png")
    plt.close(fig)


def check_configs(m: dict, req: pd.DataFrame, robots: dict, summary: pd.DataFrame, device: str | None) -> pd.DataFrame:
    """Per robot config and variant: can it decide often enough (R1), fast enough (R2), and how long does the battery last?
    Latency and power come from the run paced at R1 when there is one: that's the robot's load (a paced p95 can be
    far above flat-out: caches and clocks go cold between frames). Else flat-out, said in the source column."""
    r1, r2 = requirement(req, R1), requirement(req, R2)
    rows = []
    for robot, (dev, variants) in robots.items():
        dev = device or dev
        for v in variants:
            runs = summary[(summary.device == dev) & (summary.variant == v)]
            flat, paced = runs[runs.rate_hz == 0], runs[np.isclose(runs.rate_hz, r1)]
            if flat.empty:
                rows.append({"robot_config": robot, "device": dev, "variant": v, "source": "no results"})
                continue
            robot_load = paced.iloc[0] if len(paced) else flat.iloc[0]
            watts = next(
                (robot_load[c] for c in ("meter_w", "pmic_w") if c in robot_load and pd.notna(robot_load[c])), math.nan
            )  # meter = reference (p.27)
            rest = m["rest_w"] if m["rest_w"] is not None else math.nan
            rows.append(
                {
                    "robot_config": robot,
                    "device": dev,
                    "variant": v,
                    "source": f"paced {r1:g} Hz" if len(paced) else "flat-out",
                    "fps_max": flat.fps.iloc[0],
                    "r1_pass": flat.fps.iloc[0] >= r1,
                    "p95_ms": robot_load.p95_ms,
                    "r2_pass": robot_load.p95_ms <= r2,
                    "power_w": watts,
                    "autonomy_min": 60 * m["battery_wh"] / (rest + watts),  # NaN until rest_w and power are measured
                    "range": "to measure (#58)",
                }
            )
    return pd.DataFrame(rows)


def time_table(m: dict) -> pd.DataFrame:
    y = per_can_min(m)
    rows = []
    for area in m["surfaces_m2"]:
        x = sweep_min(area, m)
        row = {"surface_m2": area, "sweep_min": x, "per_can_min": y, "max_cans": max(0, math.floor((m["autonomy_min"] - x) / y))}
        rows.append(row | {f"t_{n}_cans_min": x + n * y for n in m["cans"]})
    return pd.DataFrame(rows)


def fig_time(table: pd.DataFrame, m: dict, inputs_note: str):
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
    title(ax, "Mission time = sweep + cans × time per can", inputs_note)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "time.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", help="read every robot config from this device's results (dry run: vm)")
    args = ap.parse_args()
    inputs, config_paths = read_mission()
    m = {name: entry["value"] for name, entry in inputs.items()}
    note = inputs_note(inputs)
    OUT.mkdir(parents=True, exist_ok=True)
    table = time_table(m)
    table.to_csv(OUT / "time.csv", index=False, float_format="%.2f")
    fig_time(table, m, note)
    print(table[["surface_m2", "sweep_min", "per_can_min", "max_cans"]].to_string(index=False, float_format="%.1f"))
    req = requirements(m)
    req.to_csv(OUT / "requirements.csv", index=False, float_format="%.3f")
    fig_range(m, requirement(req, R1), note)
    print(req[["requirement", "value", "unit"]].to_string(index=False, float_format="%.2f"))
    summary_csv = REPO / "results" / "summary.csv"
    if summary_csv.exists():
        summary = pd.read_csv(summary_csv)
        if "rate_hz" not in summary:
            raise SystemExit(f"{summary_csv.relative_to(REPO)} is older than paced runs: run python bench/analyze.py first")
        configs = check_configs(m, req, robot_devices(config_paths), summary, args.device)
        configs.insert(0, "dry_run", args.device is not None)  # a VM stands in for every device: code check, not a result
        configs.to_csv(OUT / "configs.csv", index=False, float_format="%.3f")
        print(configs.drop(columns=["dry_run", "range"], errors="ignore").to_string(index=False, float_format="%.1f"))
    print(f"-> {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
