# 0003: Can detector models

- **Status:** accepted, amended 16/12/2026 (SSDLite not fine-tuned for now, see the end)
- **Date:** 09/12/2026 · **Issue:** #11

## Context
- Mission: find and approach drink cans. 3 robot configs: Pi CPU, OAK-D Pro, Pi 5 + Hailo-8L.
- Benchmarking means comparing at least two model families, on the same data.
- Public datasets label cans, not brands.

## Options
Classes:
1. One class `can` (aluminium drink can, any brand).
2. Coca-Cola only.

Models:
1. YOLOv8n.
2. SSDLite-MobileNetV3.
3. YOLO11n.
4. YOLOv5nu.

| Candidate | CPU (ONNX / TFLite) | OAK `.blob` | Hailo-8L `.hef` |
|---|---|---|---|
| YOLOv8n | built | built | built (opt level 0, [0002](0002-hailo-calibration.md)) |
| SSDLite-MobileNetV3 | built | built | no zoo recipe |
| YOLO11n | not built | not built | not built, support in our DFC version unchecked |
| YOLOv5nu | not built | not built | no zoo recipe |
| `hsv-red` (no NN) | runs on CPU | n/a | n/a |

"Built" = in `models/manifest.yaml` (COCO weights); the `cans` fine-tunes come next.

## Decision
- One class: `can`.
- **Model A: YOLOv8n.** **Model B: SSDLite-MobileNetV3.** Both fine-tuned on the same data.
- `hsv-red` stays as the no-NN baseline.
- Not chosen: YOLO11n (not built, Hailo support in our DFC version unchecked), YOLOv5nu (no Hailo zoo recipe).
- Training data: a mix of public datasets (TACO, Open Images "Tin can", Drinking Waste, SWiM3), built by `data/build_cans.py`.
- Test set: our own OAK frames (#17). Until then, numbers are val mAP and say so.

## Because
- `can`: public datasets label cans, not brands, and the mission only cares about cans. Coca-Cola only would leave us with almost no data.
- YOLOv8n: the only family already built for all 3 targets, so it runs on every robot config.
- SSDLite: a second family is what makes it a benchmark. It runs on CPU + OAK only (no Hailo recipe, see `models/README.md` and `docs/problems.md`), so Hailo has one model.
- `hsv-red` shows what the networks buy us.

## Consequences
- Hailo results come from YOLOv8n only.
- Training needs a GPU: see "Train on Colab" in `models/README.md`.
- Revisit YOLO11n only if there is time left after the benchmark and Hailo support is checked.

## Amendment 16/12/2026: SSDLite stays on COCO weights for now
- **Decision:** only YOLOv8n is fine-tuned on cans. SSDLite stays in the latency / power benchmark with its COCO weights, with no can accuracy.
- **Because:**
  - The network's compute doesn't depend on the weights, so latency and power of the two families still compare.
  - Only 16–21/12 + 05–06/01 are left before final prep, and the benchmark runs come first.
  - Our SSDLite recipe was weak: flips only, no validation. Its accuracy gap to YOLOv8n would have been the recipe as much as the architecture.
- **Cost:** no A vs B accuracy comparison on cans. The report says so.
- **Revisit** if time is left after the device sweeps: `git log` has the removed `train_ssdlite` and `YoloFolder`.
