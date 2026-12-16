# Dataset spec

- **Sensor:** OAK-D Pro (RGB + depth kept together), phone as extra
- **Classes (rung 1):** `can` (aluminium drink can, any brand). Rung-2 test set: other cans. Negatives: red objects that aren't cans
- **Size target:** 300–500 labelled images + negatives (protocol D7). The test split counts can **instances**: ≥ 400, so recall has about ±3 pts at 90 % (Wilson 95 %)
- **Capture protocol (02/12, sight distance is a hard requirement):**
  - Tape marks on the floor at 0.5 / 1 / 1.5 / 2 / 2.5 m from the camera. Distance in the filename (`d150_<n>.png` = 1.5 m), so no depth labelling is needed
  - Camera at the robot's camera height, looking the way it's mounted. Classroom floor and light first, other floors after
  - More cans around 1–1.5 m: that's the range the sweep needs (protocol §1), and the bins need enough cans each
  - Negatives: red objects that aren't cans + empty floor, ≥ 200 frames, filename `neg_<n>.png`
  - Optional: a few drive-by videos at 0.15 m/s (robot or a cart at camera height)
- **Splits:** train / val / test / **calibration** (calibration disjoint from test), fixed seed, file lists in `data/splits/` (in git)
- **Formats:** Ultralytics YOLO txt for training (`data/cans.yaml`), COCO json for `bench/accuracy.py` (most labelling tools export both)
- **Pre-processing (part of the spec):** letterbox to a square, grey 114 padding, bilinear resize, RGB, [0, 1]: `edgetrash/preprocess.py`
- **Labelling tool + conventions:** not decided yet ([#17](https://github.com/TrashRobotEdge/EdgeTrash/issues/17)). Open: box tight on the can, occlusion rule
- **Storage:** outside git, versioned. Location: not decided yet (no issue)
- **Licence / consent:** our own photos, no faces. Licence of any public data checked before use

## Public training data
`python data/build_cans.py [--sources taco oi dw swim3]` downloads the sets into `data/raw/` (cached, ignored) and merges them into `data/cans/` (ignored). Every run rebuilds it. Then `data/splits/cans-{train,val,calib}.txt`, `data/cans.sha256` (`sha256sum -c data/cans.sha256` checks a rebuild) and `data/cans/val.json` (COCO, one category `can`).

| Source | Class kept as `can` | Dropped | Licence |
|---|---|---|---|
| [TACO](https://zenodo.org/records/3587843) (1500 annotated images, no unofficial set in the zip) | Drink can | images with Food Can or Aerosol | CC BY 4.0 |
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) via FiftyOne | Tin can (food tins too: steel vs aluminium is invisible, picking one up is harmless) | images with a group-of box | annotations CC BY 4.0, images CC BY 2.0 |
| [Drinking Waste](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification) | AluCan (id 0) | bottle boxes (kept as background), `.heic` files | CC0 |
| [SWiM3](https://github.com/Burhan-Ahmed/SWiM3-Dataset) (`Old_version/`: the only folder with the 10 classes) | Can | images with Metalcap, `_aug` copies | research / educational use |

- Images without a can but with other objects are background (empty label file), at most 10 % of each split: they teach "bottle is not a can"
- Long side resized to 1280 px, JPEG. Split per source 90 / 10, seed 0. Drinking Waste is split in blocks of 50 consecutive shots: neighbours are the same can on the same floor, moved a little, so a per-image split would put near-copies in val. `calib` = 200 images from **train**, same seed: val is the accuracy set, so calibration stays out of it (p.13). No test split: the test set is our own frames
- Needs `pip install fiftyone==1.22.1 kagglehub==1.0.2`, in its own venv or on Colab ([steps](../models/README.md#train-on-colab-no-gpu-on-the-vms)): fiftyone wants opencv-python-headless < 5, we pin 5.1. Drinking Waste downloads without a Kaggle account (1.6 GB, 16/12); if it ever asks for a token, set KAGGLE_USERNAME and KAGGLE_KEY
- Roboflow sets skipped (need an account)

Measured counts (`--sources taco`, 09/12; kept images, can boxes, background images, dropped = ambiguous + background over the cap):

| Source | Images | Can boxes | Background | Dropped |
|---|---|---|---|---|
| TACO | 164 | 227 | 15 | 1336 |
| Drinking Waste (16/12, `--sources taco dw`) | 1202 | 1128 | 119 | 3609 |
| Open Images, SWiM3 | not run yet: filled from the first full run's printout (date + command) | | | |

## COCO dry run (until our data exists)
`bash setup/setup.sh --config vm-dev` downloads COCO val2017 into `data/coco/` (ignored) and runs `python data/coco_splits.py`: 500 eval, 200 calibration (disjoint), 100 bench frames (first 100 of eval), seed 0. `data/coco_eval.py make` writes the eval annotation subset (with each image's URL + sha256); on a Pi, `data/coco_eval.py fetch` downloads the images. COCO terms (cocodataset.org): annotations CC BY 4.0, images under the Flickr terms of use. Used only to test the pipeline, images never redistributed (not in git or releases). The annotation subset is in git, so a Pi can fetch the images (`setup.sh` does).
