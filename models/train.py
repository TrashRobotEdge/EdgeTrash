"""Fine-tune one Ultralytics architecture on our dataset (COCO-pretrained start).

Training runs on Colab's GPU (models/README.md); CPU works but is slow.

    python models/train.py --arch yolov8n --data data/cans.yaml --epochs 100
    python models/train.py --arch yolov8n --data data/cans.yaml --resume

Writes models/files/<arch>-<tag>.pt. Then: models/export.py --weights that file.
Checkpoints go to runs/<arch>-<tag>/ after every epoch: if the session dies, rerun with --resume.
SSDLite isn't fine-tuned for now (ADR 0003): it is benchmarked with its COCO weights.
"""

import argparse
import shutil
from pathlib import Path

import torch

from common import REPO, ULTRALYTICS, model_path, pretrained


def train(args, device: str) -> Path:
    from ultralytics import YOLO

    run = REPO / "runs" / f"{args.arch}-{args.tag}"
    if args.resume:
        last = run / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"nothing to resume: {last} not found")
        # A finished run has epoch -1 in last.pt; Ultralytics would then quietly start a new default run
        if torch.load(last, map_location="cpu", weights_only=False).get("epoch", -1) == -1:
            raise SystemExit(f"nothing to resume: {run} already finished, weights in {run / 'weights/best.pt'}")
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(str(pretrained(args.arch)))
        model.train(
            data=str(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=0,
            deterministic=True,
            project=str(run.parent),
            name=run.name,
            exist_ok=True,
            device=0 if device == "cuda" else "cpu",
        )
    return Path(model.trainer.best)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=sorted(ULTRALYTICS))
    p.add_argument("--data", required=True, type=Path, help="Ultralytics-format dataset yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--tag", default="cans", help="weights name in the variant, e.g. cans (no '-')")
    p.add_argument("--resume", action="store_true", help="continue the interrupted run of this --arch/--tag from runs/")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] {args.arch} on {device}")
    best = train(args, device)
    out = model_path(f"{args.arch}-{args.tag}", "pt")
    shutil.copy(best, out)
    print(f"[train] {out}")


if __name__ == "__main__":
    main()
