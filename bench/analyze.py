"""Raw logs -> summary tables + figures (Benchmarking p.31, p.35). Never edit the outputs by hand.

    python bench/analyze.py                         # every device under results/raw/
    python bench/analyze.py --meter meter.csv       # add the inline meter (columns t_unix,watts)

Only results made with the model files in models/manifest.yaml count (same sha256): the others are listed, not used.

Writes results/summary.csv (one row per device x variant: median over repetitions + IQR),
results/accuracy.csv (mAP, P/R with Wilson 95 % bounds, drop vs FP32, quality gate), results/stability.csv (R8: run.py --duration-s,
p95 of the first vs last 5 min) and results/figures/*.png.
"""

import argparse
import json
import math
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter  # noqa: E402

from edgetrash.detector import read_manifest  # noqa: E402
from meta import RAW, REPO  # noqa: E402
from power import load_meter_csv  # noqa: E402

OUT, FIG = REPO / "results", REPO / "results" / "figures"
PROTOCOL = yaml.safe_load((REPO / "bench/protocol.yaml").read_text(encoding="utf-8"))
# Reference categorical palette (dataviz skill), fixed order: colour follows the variant, never its rank.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "lines.linewidth": 2,
        "savefig.dpi": 160,
    }
)


# OAK runs: the camera's own sensors (system.csv oak_* columns, edgetrash/backends/oak_telemetry.py) over the
# steady state. summary column -> (system.csv column, aggregate). temp_max_c stays the host's.
OAK_COLS = {
    "oak_temp_max_c": ("oak_temp_avg_c", "max"),
    "oak_upa_max_c": ("oak_temp_upa_c", "max"),  # SHAVE array: where the network runs
    "oak_cpu_css_pct": ("oak_cpu_css_pct", "mean"),
    "oak_cpu_mss_pct": ("oak_cpu_mss_pct", "mean"),
    "oak_ddr_peak_mib": ("oak_ddr_used_mib", "max"),
    "oak_cmx_peak_mib": ("oak_cmx_used_mib", "max"),
}


def window(df: pd.DataFrame | None, col: str, t0: float, t1: float, how: str = "mean"):
    """Mean (or max) of one column between t0 and t1. None if the column or the window is empty."""
    if df is None or col not in df:
        return None
    w = df[(df.t_unix >= t0) & (df.t_unix <= t1)][col].dropna()
    return float(w.agg(how)) if len(w) else None


def idle_power(device_dir: Path, meter: pd.DataFrame | None) -> dict:
    """Latest idle run of this device: P_idle from the PMIC and/or the meter."""
    runs = sorted((device_dir / "idle").glob("*/meta.json"))
    if not runs:
        return {}
    m = json.loads(runs[-1].read_text())
    sys_df = pd.read_csv(runs[-1].parent / "system.csv")
    return {"pmic_w": window(sys_df, "pmic_w", m["t_start"], m["t_end"]), "meter_w": window(meter, "watts", m["t_start"], m["t_end"])}


def per_run(run_dir: Path, idle: dict, meter: pd.DataFrame | None) -> tuple[dict, pd.Series]:
    m = json.loads((run_dir / "meta.json").read_text())
    frames = pd.read_csv(run_dir / "frames.csv")
    steady = frames[~frames.warmup]
    sys_df = pd.read_csv(run_dir / "system.csv")
    t0, t1, n = m["t_steady"], m["t_end"], m["steady_frames"]
    flags = sorted(set(sys_df.throttled.dropna().astype(str)) - {"0x0"}) if "throttled" in sys_df else []
    row = {
        "device": m["config"]["device"],
        "variant": m["variant"],
        "rep": m["rep"],
        "rate_hz": m.get("rate_hz") or 0.0,  # 0 = flat-out
        "kind": m.get("kind", "run"),
        "frames": n,
        "p50_ms": steady.total_ms.quantile(0.50),
        "p95_ms": steady.total_ms.quantile(0.95),
        "p99_ms": steady.total_ms.quantile(0.99),
        "pre_p50_ms": steady.pre_ms.median(),
        "infer_p50_ms": steady.infer_ms.median(),
        "post_p50_ms": steady.post_ms.median(),
        "fps": n / (t1 - t0),
        "load_s": m["load_s"],
        "cpu_pct": window(sys_df, "cpu_pct", t0, t1),
        "rss_peak_mb": float(sys_df.rss_mb.max()),
        "temp_max_c": float(sys_df.temp_c.max()) if sys_df.temp_c.notna().any() else None,
        "throttled": ",".join(flags) or None,
    }
    for name, (col, how) in OAK_COLS.items():
        if (v := window(sys_df, col, t0, t1, how)) is not None:
            row[name] = v
    for src, df, col in (("pmic", sys_df, "pmic_w"), ("meter", meter, "watts")):
        active = window(df, col, t0, t1)
        if active is not None:
            row[f"{src}_w"] = active
            row[f"{src}_peak_w"] = window(df, col, t0, t1, "max")  # p.7, p.25: average and peak
            if idle.get(f"{src}_w") is not None:  # E/inference = (P - P_idle) * T / N (p.25)
                row[f"{src}_mj_per_inf"] = (active - idle[f"{src}_w"]) * (t1 - t0) / n * 1e3
    return row, steady.total_ms


def stability(run_dir: Path, row: dict) -> dict:
    """R8: does p95 drift over a long run? First vs last stability_window_s (5 min) of the steady state."""
    frames = pd.read_csv(run_dir / "frames.csv")
    steady = frames[~frames.warmup]
    t = steady.t_unix - steady.t_unix.iloc[0]
    win = PROTOCOL["stability_window_s"]
    first, last = steady.total_ms[t < win].quantile(0.95), steady.total_ms[t > t.iloc[-1] - win].quantile(0.95)
    return {
        **{k: row[k] for k in ("device", "variant", "rate_hz", "throttled", "temp_max_c")},
        "oak_temp_max_c": row.get("oak_temp_max_c"),  # OAK: the camera heats, not the host
        "minutes": round(t.iloc[-1] / 60, 1),
        "p95_first5_ms": first,
        "p95_last5_ms": last,
        "p95_drift_pct": 100 * (last - first) / first,
    }


def iqr(s: pd.Series) -> float:
    return float(s.quantile(0.75) - s.quantile(0.25))


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    keys = ["device", "variant", "rate_hz"]  # a paced run is another workload, never in the flat-out median
    num = [c for c in runs.columns if c not in (*keys, "rep") and pd.api.types.is_numeric_dtype(runs[c])]
    g = runs.groupby(keys)
    out = g[num].median()
    out["reps"] = g.size()
    out["p95_iqr_ms"] = g.p95_ms.agg(iqr)
    out["fps_iqr"] = g.fps.agg(iqr)
    out["throttled_any"] = g.throttled.agg(lambda s: s.notna().any())
    return out.reset_index()


def reference(variant: str) -> str:
    """The 'PC' model a variant is compared to: same arch, weights and input size, unpruned, FP32 ONNX."""
    arch, tag, size = variant.split("-")[:3]
    unpruned = re.sub(r"_p\d+(ft)?$", "", tag)
    return f"{arch}-{unpruned}-{size}-fp32-onnx"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % interval of a proportion k/n (Wilson score). Accuracy is measured once on a fixed test set,
    so its uncertainty comes from the test-set size, not from repetitions (p.31: "± 95 % CI")."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def current_model(variant: str, recorded: dict | None, manifest: dict) -> bool:
    """Was this result made with today's model file? A rebuilt model must not share a median with the old one.
    HSV has no file (no sha256 on either side). A result that recorded no manifest can't be checked: not current."""
    entry = manifest.get(variant)
    return entry is not None and recorded is not None and recorded.get("sha256") == entry.get("sha256")


def accuracy_table(manifest: dict, dropped: list) -> pd.DataFrame:
    rows = []
    for p in sorted(RAW.glob("*/accuracy/*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if not current_model(r["variant"], r.get("manifest"), manifest):
            dropped.append(p)
            continue
        # <variant>@<min score>.json = a reference scored like a Hailo .hef (accuracy.py), not a result of its own
        rows.append(r | {"device": p.parent.parent.name, "ref_only": "@" in p.stem})
    if not rows:
        return pd.DataFrame()
    acc = pd.DataFrame(rows)
    for name, other in (("precision", "fp"), ("recall", "fn")):
        bounds = [wilson(int(t), int(t + o)) if pd.notna(t) else (np.nan, np.nan) for t, o in zip(acc.tp, acc[other], strict=True)]
        acc[f"{name}_lo"], acc[f"{name}_hi"] = [round(b[0], 4) for b in bounds], [round(b[1], 4) for b in bounds]
    cols = ["map50_95", "map50", "precision", "precision_lo", "precision_hi", "recall", "recall_lo", "recall_hi", "f1"]
    acc = acc[["device", "variant", "ref_only", "min_score", *cols, "tp", "fp", "fn", "n_images"]]
    # Reference scored at the same min score: a Hailo .hef drops boxes under 0.2, its FP32 reference must too
    ref = acc.groupby(["variant", "min_score"]).map50_95.max()
    acc["reference"] = acc.variant.map(reference)
    acc["drop_points"] = [
        round(100 * (ref.get((r, s), np.nan) - m), 2) for r, s, m in zip(acc.reference, acc.min_score, acc.map50_95, strict=True)
    ]
    acc["gate_pass"] = acc.drop_points.le(PROTOCOL["gate_points"]).where(acc.drop_points.notna())  # empty = no reference at that min score
    return acc.sort_values(["device", "variant"])


def chunks(items: list, n: int = len(SERIES)):
    return [items[i : i + n] for i in range(0, len(items), n)] or [[]]


def log_x(ax):
    """Log x axis with plain 1-2-5 ticks (ms values readable, not 10^2)."""
    ax.set_xscale("log")
    lo, hi = ax.get_xlim()
    ax.xaxis.set_major_locator(FixedLocator([m * 10**e for e in range(-1, 5) for m in (1, 2, 5) if lo <= m * 10**e <= hi]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())


def title(ax, text: str, label: str | None):
    ax.set_title("\n".join([text, *textwrap.wrap(label or "", 70)]), loc="left", color=INK, fontsize=10)


def fig_cdf(device: str, samples: dict, label: str | None):
    """One CDF per architecture, so a colour means the same variant within a figure and runtimes/precisions compare."""
    for arch in sorted({n.split("-")[0] for n in samples}):
        for k, names in enumerate(chunks(sorted(n for n in samples if n.split("-")[0] == arch))):
            cdf(device, arch, k, names, samples, label)


def cdf(device: str, arch: str, k: int, names: list, samples: dict, label: str | None):
    fig, ax = plt.subplots(figsize=(7, 4))
    for color, name in zip(SERIES, names, strict=False):  # names <= 8 per chunk
        x = np.sort(samples[name])
        ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=color, label=name)
    ax.axhline(0.95, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set(xlabel="pipeline latency, frame in RAM -> boxes (ms)", ylabel="fraction of frames (dashed: p95)")
    log_x(ax)
    title(ax, f"{device}, {arch}: latency CDF (all repetitions pooled)", label)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / f"latency_cdf_{device}_{arch}{f'_{k}' if k else ''}.png")
    plt.close(fig)


def fig_box(device: str, samples: dict, label: str | None):
    names = sorted(samples, key=lambda n: np.median(samples[n]))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1.4))
    ax.boxplot(
        [samples[n] for n in names],
        vert=False,
        widths=0.5,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": SERIES[0], "edgecolor": SERIES[0], "alpha": 0.35},
        medianprops={"color": INK, "linewidth": 2},
        whiskerprops={"color": MUTED},
        capprops={"color": MUTED},
    )
    ax.set_yticks(range(1, len(names) + 1), names, fontsize=7)
    ax.set(xlabel="pipeline latency (ms), whiskers 1.5 IQR, outliers hidden")
    log_x(ax)
    ax.grid(axis="y", visible=False)
    title(ax, f"{device}: latency per variant", label)
    fig.tight_layout()
    fig.savefig(FIG / f"latency_box_{device}.png")
    plt.close(fig)


def run_name(variant: str, rate_hz: float) -> str:
    """Figure label: paced runs say their rate."""
    return f"{variant} @ {rate_hz:g} Hz" if rate_hz else variant


def fig_stages(device: str, summary: pd.DataFrame, label: str | None):
    s = summary[summary.device == device].sort_values("p50_ms")
    names = [run_name(v, r) for v, r in zip(s.variant, s.rate_hz, strict=True)]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(s) + 1.8))
    left = np.zeros(len(s))
    stages = [("pre_p50_ms", "pre-processing"), ("infer_p50_ms", "inference"), ("post_p50_ms", "post-processing")]
    for color, (col, name) in zip(SERIES, stages, strict=False):
        ax.barh(names, s[col], left=left, color=color, edgecolor=SURFACE, linewidth=2, height=0.6, label=name)
        left += s[col].to_numpy()
    ax.set(xlabel="median time per stage (ms)")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", visible=False)
    title(ax, f"{device}: where the time goes", label)
    ax.legend(frameon=False, fontsize=8, loc="lower right")  # fastest variants at the bottom: short bars
    fig.tight_layout()
    fig.savefig(FIG / f"stages_{device}.png")
    plt.close(fig)


def fig_rate(device: str, summary: pd.DataFrame, label: str | None):
    """Live camera runs (bench/live_oak.py): latency and achieved fps against the camera rate, one line per variant.
    Only for variants measured at 2+ rates. Read it backwards: the rate where latency is still low and fps still
    follows the camera is the robot's setting."""
    s = summary[(summary.device == device) & (summary.rate_hz > 0)]
    variants = sorted(v for v, g in s.groupby("variant") if g.rate_hz.nunique() > 1)
    if not variants:
        return
    fig, (ax_lat, ax_fps) = plt.subplots(1, 2, figsize=(9, 3.8))
    top = s.rate_hz.max()
    ax_fps.plot([0, top], [0, top], color=MUTED, linewidth=0.8, linestyle="--")  # fps = camera rate
    for color, v in zip(SERIES, variants, strict=False):
        g = s[s.variant == v].sort_values("rate_hz")
        ax_lat.plot(g.rate_hz, g.p50_ms, color=color, marker="o", label=v)
        ax_lat.plot(g.rate_hz, g.p95_ms, color=color, linestyle="--", linewidth=1)
        ax_fps.plot(g.rate_hz, g.fps, color=color, marker="o", label=v)
    ax_lat.set(xlabel="camera rate (fps)", ylabel="latency, capture -> boxes (ms)\nsolid p50, dashed p95", ylim=(0, None))
    ax_fps.set(xlabel="camera rate (fps)", ylabel="frames through the network (fps)\ndashed: = camera rate", ylim=(0, None))
    ax_fps.legend(frameon=False, fontsize=7, loc="upper left")
    title(ax_lat, f"{device}: latency and throughput vs camera rate (median of reps)", label)
    fig.tight_layout()
    fig.savefig(FIG / f"rate_{device}.png")
    plt.close(fig)


def label_points(fig, ax, d: pd.DataFrame):
    """Direct labels; a label that would overlap an earlier one tries the next offset (points can share a mAP)."""
    placed, renderer = [], fig.canvas.get_renderer()
    for _, r in d.iterrows():
        for dy in (3, -11, 13, -21, 23, -31):
            t = ax.annotate(r.variant, (r.p95_ms, r.map50_95), textcoords="offset points", xytext=(5, dy), fontsize=7, color=INK)
            box = t.get_window_extent(renderer)
            if not any(box.overlaps(b) for b in placed):
                break
            t.remove()
        else:
            t = ax.annotate(r.variant, (r.p95_ms, r.map50_95), textcoords="offset points", xytext=(5, 3), fontsize=7, color=INK)
        placed.append(t.get_window_extent(renderer))


def fig_pareto(device: str, summary: pd.DataFrame, acc: pd.DataFrame, label: str | None):
    """Latency x accuracy for one device. A CPU variant's accuracy is the same file everywhere,
    so a device without its own accuracy runs uses the VM's (said in the title)."""
    s = summary[(summary.device == device) & (summary.rate_hz == 0)][["variant", "p95_ms"]]  # flat-out latency
    own = (acc.device == device).any()
    a = acc[(acc.device == device) & ~acc.ref_only] if own else acc[~acc.ref_only]
    d = s.merge(a.groupby("variant").map50_95.first().reset_index(), on="variant").sort_values("p95_ms")
    if d.empty:
        return
    front = d[d.map50_95 >= d.map50_95.cummax()]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(front.p95_ms, front.map50_95, color=MUTED, linewidth=1, drawstyle="steps-post", zorder=1)
    ax.scatter(d.p95_ms, d.map50_95, s=40, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=2)
    ax.set(xlabel="p95 pipeline latency (ms, median of repetitions)", ylabel="mAP@0.5:0.95")
    ax.set_xlim(d.p95_ms.min() / 1.3, d.p95_ms.max() * 3)  # room for the labels on the right
    log_x(ax)
    label_points(fig, ax, d)
    title(ax, f"{device}: accuracy vs latency, grey = Pareto front{'' if own else ' (accuracy measured on another device)'}", label)
    fig.tight_layout()
    fig.savefig(FIG / f"pareto_{device}.png")
    plt.close(fig)


def collect_runs(only_device: str | None, meter: pd.DataFrame | None, manifest: dict):
    """Read every run under results/raw/. Returns summary rows, stability rows, latency samples and labels per device,
    and the runs skipped because their model file is not today's."""
    rows, long_runs, samples, labels, dropped = [], [], {}, {}, []
    for device_dir in sorted(p for p in RAW.iterdir() if p.is_dir() and (not only_device or p.name == only_device)):
        idle = idle_power(device_dir, meter)
        for meta in sorted(device_dir.glob("*/*/meta.json")):
            if meta.parent.parent.name in ("idle", "accuracy"):
                continue
            m = json.loads(meta.read_text(encoding="utf-8"))
            if not current_model(m["variant"], m.get("manifest"), manifest):
                dropped.append(meta.parent)
                continue
            row, total = per_run(meta.parent, idle, meter)
            if row.pop("kind") == "stability":  # not a repetition: kept out of the medians
                long_runs.append(stability(meta.parent, row))
                continue
            rows.append(row)
            samples.setdefault(row["device"], {}).setdefault(run_name(row["variant"], row["rate_hz"]), []).extend(total)
            labels[row["device"]] = m["config"].get("label")
    return rows, long_runs, samples, labels, dropped


def keep_others(new: pd.DataFrame, path: Path, only_device: str | None) -> pd.DataFrame:
    """With --device, the other devices' rows already in the table stay: only this device's are replaced."""
    if not only_device or not path.exists():
        return new
    old = pd.read_csv(path)
    old = old[old.device != only_device]
    return pd.concat([old, new], ignore_index=True).sort_values(["device", "variant"], kind="stable").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meter", type=Path, help="inline meter log, columns t_unix,watts")
    ap.add_argument("--device", help="only this device: its rows and figures are replaced, the other devices' stay")
    args = ap.parse_args()
    meter = load_meter_csv(args.meter) if args.meter else None
    FIG.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest()
    rows, long_runs, samples, labels, dropped = collect_runs(args.device, meter, manifest)
    if long_runs:
        stab = keep_others(pd.DataFrame(long_runs), OUT / "stability.csv", args.device)
        stab.to_csv(OUT / "stability.csv", index=False, float_format="%.3f")
    acc = accuracy_table(manifest, dropped)
    if dropped:
        print(f"skipped {len(dropped)} results made with another model file (sha256 != models/manifest.yaml): rerun them")
        for d in dropped:
            print("  ", d.relative_to(REPO))
    if not acc.empty:
        acc.to_csv(OUT / "accuracy.csv", index=False)
        print(acc.drop(columns="reference").to_string(index=False))
    else:
        (OUT / "accuracy.csv").unlink(missing_ok=True)  # an old table would look current
    if not rows:
        print("no runs yet under results/raw/")
        return
    summary = summarize(pd.DataFrame(rows))
    keep_others(summary, OUT / "summary.csv", args.device).to_csv(OUT / "summary.csv", index=False, float_format="%.3f")
    print(
        summary[["device", "variant", "rate_hz", "reps", "p50_ms", "p95_ms", "p95_iqr_ms", "fps"]].to_string(
            index=False, float_format="%.1f"
        )
    )
    # figures are outputs: regenerate them all, no stale ones (with --device: only that device's)
    stale = [*FIG.glob(f"*_{args.device}.png"), *FIG.glob(f"*_{args.device}_*.png")] if args.device else FIG.glob("*.png")
    for old in stale:
        old.unlink()
    for device, by_variant in samples.items():
        fig_cdf(device, by_variant, labels[device])
        fig_box(device, by_variant, labels[device])
        fig_stages(device, summary, labels[device])
        fig_rate(device, summary, labels[device])
        if not acc.empty:
            fig_pareto(device, summary, acc, labels[device])
    print(f"figures -> {FIG.relative_to(REPO)}")


if __name__ == "__main__":
    main()
