"""Fine-tune one architecture on our dataset (COCO-pretrained start).

Training runs on Colab's GPU (models/README.md); CPU works but is slow.

    python models/train.py --arch yolov8n --data data/cans.yaml --epochs 100
    python models/train.py --arch ssdlite --data data/cans.yaml --epochs 100
    python models/train.py --arch ssdlite --data data/cans.yaml --epochs 100 --resume

Writes models/files/<arch>-<tag>.pt. Then: models/export.py --weights that file.
SSDLite keeps the last epoch (no validation). Checkpoints go to runs/<arch>-<tag>/ after every
epoch: if the session dies, rerun the same command with --resume.
"""

import argparse
import math
import shutil
from pathlib import Path

import torch
import yaml

from common import MODEL_DIR, REPO, pretrained

ULTRALYTICS = {"yolov5nu", "yolov8n", "yolo11n"}


def train_ultralytics(args) -> Path:
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] {args.arch} on {device}")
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


def train_ssdlite(args) -> Path:
    import ssdlite

    spec = yaml.safe_load(Path(args.data).read_text(encoding="utf-8"))
    root = Path(args.data).parent / spec.get("path", ".")
    names = list(spec["names"].values()) if isinstance(spec["names"], dict) else spec["names"]
    data = ssdlite.YoloFolder(root / spec["train"])
    # Targets differ in size per image (different box counts): keep them as lists, don't stack.
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=True, collate_fn=lambda b: tuple(zip(*b, strict=True)))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] ssdlite on {device}")
    torch.manual_seed(0)
    model = ssdlite.build(len(names)).to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=4e-5)
    steps = args.epochs * len(loader)
    # Cosine decay from lr to 0 over the whole run, stepped once per batch.
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))

    run = REPO / "runs" / f"ssdlite-{args.tag}"
    last, results = run / "last.pt", run / "results.csv"
    start = 0
    if args.resume:
        if not last.exists():
            raise SystemExit(f"nothing to resume: {last} not found")
        ckpt = torch.load(last, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start = ckpt["epoch"]
        print(f"[train] resuming after epoch {start}")
    else:
        run.mkdir(parents=True, exist_ok=True)
        results.write_text("epoch,loss\n", encoding="utf-8")

    for epoch in range(start, args.epochs):
        total = 0.0
        for images, targets in loader:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss = sum(model(images, targets).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        loss = total / len(loader)
        print(f"epoch {epoch + 1}/{args.epochs} loss {loss:.3f}")
        # After every epoch, so a Colab disconnect loses at most one.
        torch.save(
            {
                "state_dict": model.state_dict(),
                "names": names,
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "epoch": epoch + 1,
            },
            last,
        )
        with results.open("a", encoding="utf-8") as f:
            f.write(f"{epoch + 1},{loss:.4f}\n")
    out = run / "final.pt"
    torch.save({"state_dict": model.state_dict(), "names": names}, out)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=sorted(ULTRALYTICS | {"ssdlite"}))
    p.add_argument("--data", required=True, type=Path, help="Ultralytics-format dataset yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640, help="ignored for ssdlite (always 320)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--tag", default="cans", help="weights name in the variant, e.g. cans (no '-')")
    p.add_argument("--resume", action="store_true", help="continue the interrupted run of this --arch/--tag from runs/")
    args = p.parse_args()
    best = train_ultralytics(args) if args.arch in ULTRALYTICS else train_ssdlite(args)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out = MODEL_DIR / f"{args.arch}-{args.tag}.pt"
    shutil.copy(best, out)
    print(f"[train] {out}")


if __name__ == "__main__":
    main()
