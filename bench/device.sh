#!/usr/bin/env bash
# Everything one device config measures, in one command (setup/README.md, class day runbook).
#   nohup bash bench/device.sh pi5-hailo [--reps 1] > device.log 2>&1 &
# Latency first (idle + variants x reps, device still cool), then accuracy on the device's own output.
set -uo pipefail  # no -e: one failing step must not lose the rest of a long unattended run
shopt -s nullglob
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="" PYTHONIOENCODING=utf-8
PY=.venv/bin/python
CONFIG="${1:?usage: bash bench/device.sh <config> [--reps N]}"; shift
CFG=bench/configs/$CONFIG.yaml
[[ -f $CFG ]] || { echo "[XX] no $CFG"; exit 2; }
EVAL=(--split data/splits/coco-eval.txt --ann data/coco/annotations/coco-eval-subset.json)
# the results folder is the config's device: field; variants = those with a model file (TVM: compiled in S4)
read -r DEVICE variants < <(cd bench && ../$PY -c "import sys; from run import load_config; from sweep import available
c = load_config(sys.argv[1]); print(c['device'], *available(c['variants'])[0])" "../$CFG") || { echo "[XX] can't read $CFG"; exit 2; }
failed=()

echo "== latency: $CONFIG $(date -u +%FT%TZ)"
$PY bench/sweep.py --config "$CFG" "$@" || failed+=("latency (see above)")

if [[ $CONFIG == *hailo* ]]; then  # where NMS runs and its thresholds, once per .hef (protocol §3)
  mkdir -p "results/raw/$DEVICE/hef"
  for f in models/files/*-hailo.hef; do
    hailortcli parse-hef "$f" > "results/raw/$DEVICE/hef/$(basename "$f" .hef).txt" || failed+=("parse-hef $f")
  done
fi

echo "== accuracy: $CONFIG $(date -u +%FT%TZ)"
for v in $variants; do
  [[ $v == hsv-* ]] && continue  # no accuracy for the HSV baseline
  $PY bench/accuracy.py --skip-unchanged --device "$DEVICE" --variant "$v" "${EVAL[@]}" || failed+=("accuracy $v")
done

echo "== done $(date -u +%FT%TZ)"
if [[ ${#failed[@]} -gt 0 ]]; then printf '[!!] failed: %s\n' "${failed[@]}"; fi
echo "On the laptop, from the EdgeTrash folder:"
echo "  scp -r $(whoami)@$(hostname -I | awk '{print $1}'):$PWD/results/raw/$DEVICE results/raw/"
[[ ${#failed[@]} -eq 0 ]]
