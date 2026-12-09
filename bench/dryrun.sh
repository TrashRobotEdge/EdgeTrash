#!/usr/bin/env bash
# The whole VM dry run in one command: every model file, accuracy, latency, tables and figures.
# COCO weights, so it checks the pipeline, not a device (protocol step 2). Needs: setup.sh --config vm-dev.
#   bash bench/dryrun.sh models     # only when you change a model: every model file + models/manifest.yaml (else: bash models/fetch.sh)
#   bash bench/dryrun.sh measure    # accuracy (skipped when model and inputs are unchanged), latency, tables, figures, mission check (~30 min on the VM)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="" PYTHONIOENCODING=utf-8
PY=.venv/bin/python
CALIB=data/splits/coco-calib.txt
EVAL=(--split data/splits/coco-eval.txt --ann data/coco/annotations/coco-eval-subset.json)

if [[ "${1:-}" == models ]]; then  # models/README.md
$PY -c "import litert_torch" 2>/dev/null || { echo "[XX] no export tools in .venv (ARM?): bash models/fetch.sh instead"; exit 1; }
$PY models/export.py --arch yolov8n --to onnx-fp32 onnx-int8 tflite-fp32 tflite-int8 --calib $CALIB
$PY models/export.py --arch yolov8n --size 320 --to onnx-fp32
$PY models/prune.py --arch yolov8n --target 0.5
$PY models/export.py --arch yolov8n --weights models/files/yolov8n-coco_p51.pt --to onnx-fp32
$PY models/export.py --arch ssdlite --to onnx-fp32 onnx-int8 tflite-fp32 tflite-int8 --calib $CALIB
$PY models/compile_oak.py --variant yolov8n-coco-640-fp32-onnx
$PY models/compile_oak.py --variant ssdlite-coco-320-fp32-onnx
$PY models/compile_hailo.py --zoo yolov8n
elif [[ "${1:-}" == measure ]]; then  # accuracy on 500 COCO images, then latency (idle + variants x reps, interleaved)
for v in $($PY -c "import yaml; print(*yaml.safe_load(open('bench/configs/vm-dev.yaml'))['variants'])"); do
  [[ $v == hsv-* ]] && continue  # no accuracy for the HSV baseline
  $PY bench/accuracy.py --skip-unchanged --device vm --variant "$v" "${EVAL[@]}"
done
# FP32 reference for the Hailo .hef files, scored like them: boxes under 0.2 dropped (protocol §3)
$PY bench/accuracy.py --skip-unchanged --device vm --variant yolov8n-coco-640-fp32-onnx --min-score 0.2 "${EVAL[@]}"
$PY bench/sweep.py --config bench/configs/vm-dev.yaml
$PY bench/analyze.py
$PY bench/mission.py --device vm  # dry run: every robot config read from the VM results
else
  echo "usage: bash bench/dryrun.sh models|measure"; exit 2
fi
