"""Merge four public datasets into one single-class dataset: `can` (aluminium drink can, any brand).

    python data/build_cans.py                        # all four sources
    python data/build_cans.py --sources taco swim3

Raw downloads are cached in data/raw/ (a re-run does not download again). Every run rebuilds data/cans/ from
scratch: images (long side <= 1280, JPEG), YOLO labels, val.json (COCO, for bench/accuracy.py), then the
committed files data/splits/cans-{train,val,calib}.txt and data/cans.sha256. Rules and sources: data/README.md.
"""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import cv2

REPO = Path(__file__).resolve().parent.parent
SEED, VAL_FRACTION, N_CALIB = 0, 0.1, 200
MAX_SIDE, JPEG_QUALITY = 1280, 90
BACKGROUND_MAX = 0.10  # share of background images in each split
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

# Each source function returns (items, dropped):
#   items   = [(name, image_path, boxes)], boxes = [(cx, cy, w, h)] normalised; [] = background image
#   dropped = number of images left out (ambiguous classes, group boxes, ...)


def download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, part)  # urllib: Zenodo answers 403 to curl from some networks
    part.rename(dest)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def taco(raw: Path):
    zip_file = raw / "TACO.zip"
    root = raw / "TACO/data"
    if not root.exists():
        if not zip_file.exists():
            download("https://zenodo.org/api/records/3587843/files/TACO.zip/content", zip_file)
        if md5(zip_file) != "e9149407d883e21a8d224feef8210920":  # from the Zenodo record
            raise SystemExit(f"{zip_file}: md5 differs from the Zenodo record, delete it and re-run")
        with zipfile.ZipFile(zip_file) as z:
            z.extractall(raw, [n for n in z.namelist() if n.startswith("TACO/data/")])
    coco = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    per_image = {}
    for a in coco["annotations"]:
        per_image.setdefault(a["image_id"], []).append(a)
    items, dropped = [], 0
    for im in sorted(coco["images"], key=lambda i: i["file_name"]):
        anns = per_image.get(im["id"], [])
        kinds = {names[a["category_id"]] for a in anns}
        path = root / im["file_name"]
        if kinds & {"Food Can", "Aerosol"} or not path.exists():  # ambiguous: can or not?
            dropped += 1
            continue
        w, h = im["width"], im["height"]
        boxes = []
        for a in anns:
            if names[a["category_id"]] == "Drink can":
                x, y, bw, bh = a["bbox"]
                boxes.append(((x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
        items.append((im["file_name"].removesuffix(".jpg"), path, boxes))
    return items, dropped


def oi(raw: Path):
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        raise SystemExit("Open Images needs FiftyOne: pip install fiftyone==1.22.1 (own venv or Colab, see data/README.md)") from None
    fo.config.dataset_zoo_dir = str(raw)
    items, dropped = [], 0
    for split in ("train", "validation", "test"):
        ds = foz.load_zoo_dataset(
            "open-images-v7", split=split, label_types=["detections"], classes=["Tin can"], only_matching=True, drop_existing_dataset=True
        )
        for s in ds:
            dets = s.ground_truth.detections
            if any(d.IsGroupOf for d in dets):  # one box around several cans
                dropped += 1
                continue
            boxes = []
            for d in dets:
                x, y, w, h = d.bounding_box
                boxes.append((x + w / 2, y + h / 2, w, h))
            items.append((Path(s.filepath).stem, Path(s.filepath), boxes))
    return items, dropped


def read_rows(label_file: Path) -> list[tuple[int, tuple]]:
    rows = [line.split() for line in label_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(int(r[0]), tuple(float(v) for v in r[1:5])) for r in rows]


def find_image(label_file: Path) -> Path | None:
    stem = label_file.with_suffix("")
    images = Path(str(stem).replace("/labels/", "/images/"))
    for suffix in IMAGE_SUFFIXES + tuple(s.upper() for s in IMAGE_SUFFIXES):
        if images.with_suffix(suffix).exists():
            return images.with_suffix(suffix)
    return None


def dw(raw: Path):
    # Layout (checked 16/12): Images_of_Waste/YOLO_imgs/<Class><n>.jpg + .txt side by side, no names file.
    # Class 0 = AluCan (every AluCan* file has id 0; 1-3 = Glass, HDPEM, PET).
    try:
        import kagglehub
    except ImportError:
        raise SystemExit("Drinking Waste needs kagglehub: pip install kagglehub==1.0.2") from None
    os.environ.setdefault("KAGGLEHUB_CACHE", str(raw))
    try:
        root = Path(kagglehub.dataset_download("arkadiyhacks/drinking-waste-classification"))
    except Exception as e:
        raise SystemExit(
            f"Kaggle download failed ({e}). If it asks for credentials: kaggle.com > Settings > Create New Token,"
            " then set KAGGLE_USERNAME and KAGGLE_KEY"
        ) from e
    items = []
    for label_file in sorted(root.rglob("YOLO_imgs/*.txt")):
        image = find_image(label_file)  # None for the few .heic files: OpenCV can't read them
        if image:
            items.append((label_file.stem, image, [b for c, b in read_rows(label_file) if c == 0]))
    return items, 0


def dw_group(key: str) -> str:
    """Consecutive shots are the same can on the same background, moved a little (AluCan1,000-1,004):
    blocks of 50 go to train or val together, so val doesn't hold near-copies of train images."""
    name, number = re.fullmatch(r"([A-Za-z]+)([\d,]*)", key).groups()
    return f"{name}{int(number.replace(',', '') or 0) // 50}"


def swim3(raw: Path):
    # Old_version has the 10 classes of classes.txt; the other folders only Plastic / Paper / Metal.
    # Names with "_aug" are Roboflow copies of another image: they would leak between train and val.
    if not (raw / "Old_version").exists():
        # clone next to raw and rename when done: a half-finished clone would make the re-run fail
        tmp = raw.with_name(raw.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "https://github.com/Burhan-Ahmed/SWiM3-Dataset", str(tmp)],
            check=True,
        )
        subprocess.run(["git", "-C", str(tmp), "sparse-checkout", "set", "--no-cone", "/Old_version", "/classes.txt"], check=True)
        shutil.rmtree(raw, ignore_errors=True)
        tmp.rename(raw)
    names = re.findall(r"'(\w+)'", (raw / "classes.txt").read_text(encoding="utf-8"))
    can_id, drop_ids = names.index("Can"), {names.index("Metalcap")}  # SprayCans is not in this version's classes
    items, dropped = [], 0
    for label_file in sorted((raw / "Old_version/labels").glob("*.txt")):
        image = find_image(label_file)
        if "_aug" in label_file.stem or image is None:
            continue
        rows = read_rows(label_file)
        if any(c in drop_ids for c, _ in rows):
            dropped += 1
            continue
        items.append((label_file.stem, image, [b for c, b in rows if c == can_id]))
    return items, dropped


SOURCES = {"taco": taco, "oi": oi, "dw": dw, "swim3": swim3}
GROUPS = {"dw": dw_group}  # sources whose near-duplicate images must stay in one split


def split(items, group):
    """Seeded 90/10 split by group (group(key) -> group name; most sources: one image per group), then background images capped at
    BACKGROUND_MAX of each split. Returns train, val, n_capped."""
    items = sorted(items, key=lambda i: i[0])
    keys = sorted({group(i[0]) for i in items})
    random.Random(SEED).shuffle(keys)
    val_keys = set(keys[: round(len(keys) * VAL_FRACTION)])
    random.Random(SEED).shuffle(items)  # the background cap then keeps a random subset
    out, capped = [], 0
    for part in ([i for i in items if group(i[0]) not in val_keys], [i for i in items if group(i[0]) in val_keys]):
        pos = [i for i in part if i[2]]
        bg = [i for i in part if not i[2]]
        keep = int(len(pos) * BACKGROUND_MAX / (1 - BACKGROUND_MAX))
        capped += max(len(bg) - keep, 0)
        out.append(pos + bg[:keep])
    return out[0], out[1], capped


def write_image(src: Path, dest: Path, boxes):
    """Resize to long side <= MAX_SIDE (keeps the aspect ratio, so the normalised boxes stay valid), write JPEG + YOLO label.
    Returns (width, height, boxes clipped to the image) or None if the image can't be read."""
    img = cv2.imread(str(src))  # applies the EXIF rotation, like the annotation tools
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    label = dest.parents[2] / "labels" / dest.parent.name / (dest.stem + ".txt")
    label.parent.mkdir(parents=True, exist_ok=True)
    clipped = []
    for cx, cy, bw, bh in boxes:
        x0, y0, x1, y1 = max(cx - bw / 2, 0), max(cy - bh / 2, 0), min(cx + bw / 2, 1), min(cy + bh / 2, 1)
        if x1 > x0 and y1 > y0:
            clipped.append(((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    label.write_text("".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in clipped), encoding="utf-8")
    return img.shape[1], img.shape[0], clipped


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_coco_val(val_json: Path, val_paths, written):
    """COCO ground truth of the val split, for bench/accuracy.py."""
    images, annotations = [], []
    for i, image_path in enumerate(val_paths, 1):
        w, h, boxes = written[Path(image_path).name]
        images.append({"id": i, "file_name": Path(image_path).name, "width": w, "height": h})
        for cx, cy, bw, bh in boxes:
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": i,
                    "category_id": 1,
                    "bbox": [(cx - bw / 2) * w, (cy - bh / 2) * h, bw * w, bh * h],
                    "area": bw * w * bh * h,
                    "iscrowd": 0,
                }
            )
    coco = {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "can"}]}
    val_json.write_text(json.dumps(coco), encoding="utf-8")


def write_checksums(out: Path):
    checked = sorted(p for d in ("images", "labels") for p in (out / d).rglob("*") if p.is_file())
    (REPO / "data/cans.sha256").write_text("".join(f"{sha256(p)}  {p.relative_to(REPO)}\n" for p in checked), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", nargs="+", choices=sorted(SOURCES), default=list(SOURCES))
    ap.add_argument("--raw", type=Path, default=REPO / "data/raw", help="download cache")
    ap.add_argument("--out", type=Path, default=REPO / "data/cans")
    args = ap.parse_args()
    args.out = args.out.resolve()
    if not args.out.is_relative_to(REPO):  # the split lists store paths relative to the repo
        raise SystemExit(f"--out must be inside the repo ({REPO}), got {args.out}")

    shutil.rmtree(args.out, ignore_errors=True)
    files = {"train": [], "val": []}  # image paths relative to the repo
    written, rows = {}, []
    for name in args.sources:
        items, dropped = SOURCES[name](args.raw / name)
        if not items:
            raise SystemExit(f"{name}: 0 images, check the download layout in {args.raw / name}")
        train, val, capped = split(items, GROUPS.get(name, lambda key: key))
        n_images = n_boxes = n_bg = 0
        for part, chosen in (("train", train), ("val", val)):
            for key, src, boxes in chosen:
                dest = args.out / "images" / part / (re.sub(r"[^\w.-]", "_", f"{name}_{key}") + ".jpg")
                result = write_image(src, dest, boxes)
                if result is None:
                    dropped += 1
                    continue
                files[part].append(dest.relative_to(REPO))
                written[dest.name] = result
                n_images += 1
                n_boxes += len(result[2])
                if not boxes:
                    n_bg += 1
        rows.append((name, n_images, n_boxes, n_bg, dropped + capped))

    splits = REPO / "data/splits"
    splits.mkdir(exist_ok=True)
    lists = {part: sorted(str(p) for p in paths) for part, paths in files.items()}
    # From train: val is what bench/accuracy.py scores, and calibration must stay out of it (Benchmarking p.13)
    lists["calib"] = sorted(random.Random(SEED).sample(lists["train"], min(N_CALIB, len(lists["train"]))))
    for part, paths in lists.items():
        (splits / f"cans-{part}.txt").write_text("".join(p + "\n" for p in paths), encoding="utf-8")

    write_coco_val(args.out / "val.json", lists["val"], written)
    write_checksums(args.out)

    print(f"{'source':8} {'images':>7} {'can boxes':>10} {'background':>11} {'dropped':>8}")
    for row in rows:
        print(f"{row[0]:8} {row[1]:7} {row[2]:10} {row[3]:11} {row[4]:8}")
    print(f"train {len(lists['train'])}, val {len(lists['val'])}, calib {len(lists['calib'])}")


if __name__ == "__main__":
    main()
