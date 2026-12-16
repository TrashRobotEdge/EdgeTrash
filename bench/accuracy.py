"""Accuracy of one variant, measured on the device's own output (Benchmarking p.8, p.31).

    python bench/accuracy.py --device vm --variant yolov8n-coco-640-fp32-onnx \
        --split data/splits/coco-eval.txt --ann data/coco/annotations/coco-eval-subset.json

Writes results/raw/<device>/accuracy/<variant>.json: mAP@0.5:0.95, mAP@0.5 (COCO tools, all boxes
above --min-score), and precision / recall / F1 at the operating threshold (--conf, IoU 0.5).

--min-score: 0.001 (COCO protocol), or the .hef's nms_scores_th for Hailo variants (boxes under it never
leave the device). Their FP32 reference must be scored the same way (written as <variant>@<min-score>.json):
    python bench/accuracy.py --device vm --variant yolov8n-coco-640-fp32-onnx --min-score 0.2 --split ... --ann ...

--skip-unchanged: do nothing if that file already holds a result for the same manifest entry, split, annotations,
--conf, NMS iou (protocol.yaml) and --min-score (bench/dryrun.sh uses it).
"""

import argparse
import contextlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from edgetrash import load_variant
from edgetrash.detector import read_manifest, sha256
from meta import PROTOCOL, RAW, REPO, run_meta

COCO_MIN_SCORE = 0.001  # COCO protocol: keep (almost) every box for mAP


def category_ids(classes, coco: COCO) -> list[int]:
    """Model class index -> COCO category id."""
    if classes == "coco80":
        return sorted(coco.getCatIds())  # Ultralytics' 80 classes are COCO's ids in order
    if classes == "coco91":
        return list(range(1, 92))  # torchvision: label l is COCO id l; we dropped background (0)
    by_name = {c["name"]: c["id"] for c in coco.loadCats(coco.getCatIds())}
    return [by_name[n] for n in classes]


def area(b: np.ndarray) -> np.ndarray:
    return (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x0, y0 = np.maximum(box[0], boxes[:, 0]), np.maximum(box[1], boxes[:, 1])
    x1, y1 = np.minimum(box[2], boxes[:, 2]), np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return inter / (area(box) + area(boxes) - inter + 1e-9)


def xyxy(b):
    return np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]])


def precision_recall(dets: list[dict], coco: COCO, image_ids: list[int], conf: float):
    """Greedy one-to-one matching at IoU >= 0.5, all classes pooled (micro average). Returns tp, fp, fn."""
    tp = fp = fn = 0
    by_image = {}
    for d in dets:
        if d["score"] >= conf:
            by_image.setdefault(d["image_id"], []).append(d)
    for img in image_ids:
        gts = coco.loadAnns(coco.getAnnIds(imgIds=img, iscrowd=False))
        mine = by_image.get(img, [])
        for cat in {a["category_id"] for a in gts} | {d["category_id"] for d in mine}:
            g = np.array([xyxy(a["bbox"]) for a in gts if a["category_id"] == cat]).reshape(-1, 4)
            used = np.zeros(len(g), bool)
            for x in sorted((d for d in mine if d["category_id"] == cat), key=lambda d: -d["score"]):
                ious = iou(xyxy(x["bbox"]), g) if len(g) else np.zeros(0)
                j = int(np.argmax(ious)) if len(ious) else -1
                if j >= 0 and ious[j] >= 0.5 and not used[j]:
                    used[j] = True
                    tp += 1
                else:
                    fp += 1
            fn += int((~used).sum())
    return tp, fp, fn


def predict(det, paths: list[Path], coco: COCO, cats: list[int]) -> tuple[list[dict], list[int]]:
    """Run the detector on every image. Returns COCO-format results and the image ids, in order."""
    by_file = {im["file_name"]: im["id"] for im in coco.dataset["images"]}
    results, image_ids = [], []
    for i, path in enumerate(paths):
        image_ids.append(by_file[path.name])
        for d in det(cv2.imread(str(path)))[0]:
            x0, y0, x1, y1 = d.box
            results.append({"image_id": image_ids[-1], "category_id": cats[d.cls], "bbox": [x0, y0, x1 - x0, y1 - y0], "score": d.score})
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(paths)}")
    return results, image_ids


def coco_map(coco: COCO, results: list[dict], image_ids: list[int]) -> np.ndarray:
    """COCOeval stats: [0] is mAP@0.5:0.95, [1] is mAP@0.5."""
    with contextlib.redirect_stdout(io.StringIO()):
        # loadRes fails on an empty list (a detector that found nothing): score against an empty COCO instead
        ev = COCOeval(coco, coco.loadRes(results) if results else COCO(), "bbox")
        ev.params.imgIds = image_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev.stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--device", required=True, help="the config's device: field (vm, pi5-hailo...), names the results folder results/raw/<device>/"
    )
    ap.add_argument("--variant", required=True)
    ap.add_argument("--split", type=Path, required=True, help="image list, one path per line")
    ap.add_argument("--ann", type=Path, required=True, help="COCO-format annotations json")
    ap.add_argument("--conf", type=float, default=PROTOCOL["conf"], help="operating threshold for P/R/F1 (default: protocol.yaml)")
    ap.add_argument("--min-score", type=float, help="lowest score kept for mAP (default: the variant's nms_scores_th, else 0.001)")
    ap.add_argument("--skip-unchanged", action="store_true", help="skip if the existing result has the same model and inputs")
    args = ap.parse_args()

    v = read_manifest()[args.variant]
    default = v.get("nms_scores_th", COCO_MIN_SCORE)
    min_score = args.min_score if args.min_score is not None else default
    suffix = "" if min_score == default else f"@{min_score}"
    dest = RAW / args.device / "accuracy" / f"{args.variant}{suffix}.json"
    # What the result depends on: the model file (via its manifest entry) and the inputs
    inputs = {
        "manifest": v,
        "split_sha256": sha256(args.split),
        "ann_sha256": sha256(args.ann),
        "conf": args.conf,
        "iou": PROTOCOL["iou"],
        "min_score": min_score,
    }
    if args.skip_unchanged and dest.exists():
        old = json.loads(dest.read_text(encoding="utf-8"))
        if all(old.get(k) == val for k, val in inputs.items()):
            print(f"{dest.name}: same model and inputs, skipped")
            return

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(args.ann))
    det = load_variant(args.variant, conf=min_score, iou=PROTOCOL["iou"])
    paths = [REPO / line.strip() for line in args.split.read_text(encoding="utf-8").splitlines() if line.strip()]
    results, image_ids = predict(det, paths, coco, category_ids(v["classes"], coco))
    stats = coco_map(coco, results, image_ids)
    tp, fp, fn = precision_recall(results, coco, image_ids, args.conf)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    out = {
        "variant": args.variant,
        "split": str(args.split),
        "n_images": len(paths),
        "ann": str(args.ann),
        **inputs,
        "map50_95": round(float(stats[0]), 4),
        "map50": round(float(stats[1]), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "backend": det.backend.info(),
        "meta": run_meta(),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("variant", "map50_95", "map50", "precision", "recall", "f1")}))


if __name__ == "__main__":
    main()
