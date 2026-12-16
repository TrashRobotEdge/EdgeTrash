# Models

**No model files in git.** They live in `models/files/` (ignored). Each one is listed in `manifest.yaml` (in git) with its SHA-256, size, settings, tool versions and **the exact command that built it**. `edgetrash` refuses to load a file whose checksum doesn't match.

**Download** (no need to rebuild): `bash models/fetch.sh` gets every file of the current release (`TAG` in `fetch.sh`), `bash models/fetch.sh FILE...` only those (`setup/setup.sh` on a Pi and TrashLocalisation's setup do this). Files already there with the right checksum are skipped. Files made on a Pi (TVM `.so`) aren't in the release: rebuild them there. Rebuilt a model? Publish a new release and bump `TAG`.

Variant name = `<arch>-<weights>-<input size>-<precision>-<runtime>`, e.g. `yolov8n-coco-640-int8-tflite`. `weights` = `coco` (pretrained), `zoo` (vendor file), our tag (e.g. `cans`), `_p<N>` = N % of MACs pruned.

| Step | Command (VM; training: Colab) | Gives |
|---|---|---|
| Fine-tune (on Colab, [below](#train-on-colab-no-gpu-on-the-vms)) | `python models/train.py --arch yolov8n\|yolo11n\|yolov5nu\|ssdlite --data data/cans.yaml [--resume]` | `files/<arch>-cans.pt` |
| Prune (structured) | `python models/prune.py --arch yolov8n --weights models/files/yolov8n-cans.pt --target 0.5 --data data/cans.yaml` | `files/yolov8n-cans_p<N>ft.pt` (N = % of MACs removed, as measured; `ft` = fine-tuned after pruning) |
| CPU formats | `python models/export.py --arch yolov8n --weights … --to onnx-fp32 onnx-int8 tflite-fp32 tflite-int8 --calib data/splits/<calib>.txt [--size 320]` | ONNX FP32, ORT INT8 (static QDQ), LiteRT FP32 / INT8 (static) |
| OAK | `python models/compile_oak.py --variant <…-fp32-onnx>` | `.blob` FP16 (Luxonis online converter) |
| Hailo | `.venv-hailo/bin/python models/compile_hailo.py --variant <…-fp32-onnx> --calib …` · `--zoo yolov8n` for the vendor reference | `.hef` INT8 |
| TVM | `python models/compile_tvm.py --variant <…-fp32-onnx> --target pi4\|pi5` (on that Pi: TVM conflicts with the VM's litert-torch) | `.so`, untuned |

Known gaps (see [docs/problems.md](../docs/problems.md)): no FP16 TFLite (litert-torch, our one TFLite converter, has no FP16 mode) · Hailo: no zoo recipe for YOLOv5nu / SSDLite · a pruned model without `--data` (no fine-tune) detects nothing (mAP 0.0 at 51 %, scores near 0 already at 7 %).

## Train on Colab (no GPU on the VMs)

Free tier: T4 GPU, the session can drop at any time. So every epoch is written to Drive and `--resume` picks up from there. One cell per step:

1. Runtime > Change runtime type > **T4 GPU**.
2. Drive (checkpoints and results live there):
   ```python
   from google.colab import drive

   drive.mount("/content/drive")
   ```
3. Repo (`%cd` because each `!` line is its own shell):
   ```
   !git clone https://github.com/TrashRobotEdge/EdgeTrash
   %cd /content/EdgeTrash
   ```
4. Data first (fiftyone wants opencv < 5, the repo pins 5.1, so the repo install comes after):
   ```
   !pip install fiftyone==1.22.1 kagglehub==1.0.2
   !python data/build_cans.py
   ```
   - 4 sources -> `data/cans/`, splits, `data/cans.sha256`. Kaggle may ask for `KAGGLE_USERNAME` / `KAGGLE_KEY` ([data/README.md](../data/README.md))
   - Add `--raw /content/drive/MyDrive/edgetrash/raw` to keep the downloads across a disconnect, if Drive has room (download sizes: not measured yet, check on the first run)
   - Rebuilding data after step 5 needs a fresh runtime (opencv clash)
5. Install and check the GPU:
   ```
   !pip install -e ".[train]"
   !python -c "import cv2, torch; print(cv2.__version__, torch.cuda.is_available())"
   ```
   Expect `5.1.0 True`. `False`: back to step 1.
6. Runs go to Drive (every epoch):
   ```
   !mkdir -p /content/drive/MyDrive/edgetrash/runs && ln -s /content/drive/MyDrive/edgetrash/runs runs
   ```
7. Train (prints the device it uses):
   ```
   !python models/train.py --arch yolov8n --data data/cans.yaml
   !python models/train.py --arch ssdlite --data data/cans.yaml
   ```
   - Ultralytics writes `runs/<arch>-cans/` (`weights/last.pt`, `best.pt`, `results.csv`, `args.yaml`, plots) every epoch. SSDLite writes `runs/ssdlite-cans/last.pt` + `results.csv` every epoch
   - Final weights: `models/files/<arch>-cans.pt`
8. **Disconnected?** Redo steps 2, 3, 5, 6 (and 4 if the data isn't cached on Drive), then the same train command plus `--resume`. It continues that arch's run from `runs/`.
9. Zip back to Drive:
   ```
   !zip -r /content/drive/MyDrive/cans.zip models/files/*-cans.pt data/splits/cans-*.txt data/cans.sha256 \
     data/cans/val.json data/cans/images/val data/cans/labels/val
   ```

Training logs: `runs/*/results.csv` and `args.yaml` stay on Drive. Copy them into `results/training/<arch>-cans/` and commit them: every number we report traces to a results file, a command and a commit.

Back on the VM: unzip `cans.zip` at the repo root, `sha256sum -c --ignore-missing data/cans.sha256` (only val came back: it holds the INT8 calibration and accuracy images), commit the splits + `data/cans.sha256`, then export with `models/export.py` (table above).
