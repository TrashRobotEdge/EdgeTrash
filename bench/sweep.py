"""All variants of one device config x N repetitions (Benchmarking p.28, p.31).

    python bench/sweep.py --config bench/configs/pi5-cpu.yaml

Idle baseline first, then each repetition runs every variant in a new random order
(interleaved, seed = rep), each in a fresh process, with a cool-down in between.
Variants whose model file is missing are skipped, a run that crashes (idle or variant) is logged and the sweep
goes on (an unattended run must not lose the rest): both are listed at the end, exit code 1 on a crash.
"""

import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

from edgetrash.detector import MODEL_DIR, read_manifest
from run import load_config

HERE = Path(__file__).resolve().parent


def available(variants: list[str]) -> tuple[list[str], list[str]]:
    manifest = read_manifest()
    ok = [v for v in variants if v in manifest and (not manifest[v].get("file") or (MODEL_DIR / manifest[v]["file"]).exists())]
    return ok, [v for v in variants if v not in ok]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--reps", type=int, help="override the config's reps")
    ap.add_argument("--no-idle", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    variants, missing = available(cfg["variants"])
    run = [sys.executable, str(HERE / "run.py"), "--config", str(args.config)]
    failed = []
    if not args.no_idle and subprocess.run([*run, "--idle"]).returncode:
        failed.append("idle")
    for rep in range(args.reps or cfg["reps"]):
        order = variants[:]
        random.Random(rep).shuffle(order)
        for v in order:
            time.sleep(cfg["cooldown_s"])
            if subprocess.run([*run, "--variant", v, "--rep", str(rep)]).returncode:
                failed.append(f"{v} rep {rep}")
    if missing:
        print("skipped (no model file / not in manifest):", ", ".join(missing))
    if failed:
        sys.exit(f"FAILED: {', '.join(failed)} (traceback above)")


if __name__ == "__main__":
    main()
