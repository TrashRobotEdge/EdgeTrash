#!/usr/bin/env bash
# Everything one device config measures, in one command (setup/README.md, class day runbook).
#   nohup bash bench/device.sh pi5-hailo [--reps 1] > device.log 2>&1 &
# Latency first (idle + variants x reps, device still cool), then accuracy on the device's own output.
#   1. latency:  bench/sweep.py -> bench/run.py per variant/rep -> results/raw/<device>/<variant>/<utc>-rep<k>/
#   2. Hailo:    hailortcli parse-hef per .hef                   -> results/raw/<device>/hef/<name>.txt
#   3. accuracy: bench/accuracy.py per variant                   -> results/raw/<device>/accuracy/<variant>.json
# Exit code 0 only if every step passed. Nothing is copied off the Pi: it prints the scp line for that.
set -uo pipefail  # no -e: one failing step must not lose the rest of a long unattended run
shopt -s nullglob  # a glob with no match expands to nothing (no .hef = no loop), not to the literal pattern
cd "$(dirname "${BASH_SOURCE[0]}")/.."  # repo root, wherever it's called from: every path below is relative to it
export PYTHONPATH="" PYTHONIOENCODING=utf-8  # a sourced ROS setup puts its own packages on PYTHONPATH
PY=.venv/bin/python  # the venv's python directly, no need to activate it
CONFIG="${1:?usage: bash bench/device.sh <config> [--reps N]}"; shift  # after shift, "$@" = the rest, for sweep.py
CFG=bench/configs/$CONFIG.yaml
[[ -f $CFG ]] || { echo "[XX] no $CFG"; exit 2; }
EVAL=(--split data/splits/coco-eval.txt --ann data/coco/annotations/coco-eval-subset.json)
# the results folder is the config's device: field; variants = those with a model file (TVM: compiled in S4)
# Python prints "<device> <v1> <v2> ...": read puts the first word in DEVICE, the rest in variants.
# It runs from bench/ so it can import run.py and sweep.py, hence the ../ paths.
read -r DEVICE variants < <(cd bench && ../$PY -c "import sys; from run import load_config; from sweep import available
c = load_config(sys.argv[1]); print(c['device'], *available(c['variants'])[0])" "../$CFG") || { echo "[XX] can't read $CFG"; exit 2; }
failed=()  # steps that failed, listed at the end

echo "== latency: $CONFIG $(date -u +%FT%TZ)"
# idle baseline, then every variant x reps in a fresh process each; skips missing models itself
$PY bench/sweep.py --config "$CFG" "$@" || failed+=("latency (see above)")

if [[ $CONFIG == *hailo* ]]; then  # where NMS runs and its thresholds, once per .hef (protocol §3)
  mkdir -p "results/raw/$DEVICE/hef"
  for f in models/files/*-hailo.hef; do
    hailortcli parse-hef "$f" > "results/raw/$DEVICE/hef/$(basename "$f" .hef).txt" || failed+=("parse-hef $f")
  done
fi

echo "== accuracy: $CONFIG $(date -u +%FT%TZ)"
# 500 COCO images through each variant on this device. --skip-unchanged: a re-run skips results already done
for v in $variants; do  # unquoted on purpose: split into one word per variant
  [[ $v == hsv-* ]] && continue  # no accuracy for the HSV baseline
  $PY bench/accuracy.py --skip-unchanged --device "$DEVICE" --variant "$v" "${EVAL[@]}" || failed+=("accuracy $v")
done

echo "== done $(date -u +%FT%TZ)"
if [[ ${#failed[@]} -gt 0 ]]; then printf '[!!] failed: %s\n' "${failed[@]}"; fi
echo "On the laptop, from the EdgeTrash folder:"
echo "  scp -r $(whoami)@$(hostname -I | awk '{print $1}'):$PWD/results/raw/$DEVICE results/raw/"
[[ ${#failed[@]} -eq 0 ]]  # last command = the script's exit code
