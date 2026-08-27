# Weed vs. Crop Detection with YOLOv8

An object detection pipeline that distinguishes crop plants from weeds in field images, built on **YOLOv8** (Ultralytics) and trained/run on Google Colab (T4 GPU).

The project focuses as much on the **data engineering** side of the problem — cleaning noisy annotations and correcting a heavy class imbalance — as it does on the model training itself, since real-world agricultural datasets are rarely clean or balanced out of the box.

---

## Problem

Given field images containing both crop plants and weeds, detect and classify each instance so that, downstream, an automated system (e.g. a precision sprayer or robotic weeder) could act only on the weeds. The raw dataset used here was heavily skewed toward weed instances, with comparatively few labeled crop instances — a common issue in agricultural CV datasets — which had to be addressed before training could be meaningful.

## Approach

**1. Data pipeline & cleaning**
- Pulls train/test data from Google Drive into local Colab storage for faster I/O.
- Performs an 80/20 train/val split from the training set, keeping the held-out test set completely separate.
- **Label sanitization**: removes tiny "phantom" boxes below a size threshold (likely annotation noise/dirt specks), clips boxes to valid image bounds, and fixes a class-index swap found in the source labels.

**2. Class imbalance handling**
- Audits instance counts per class after cleaning.
- Applies **targeted minority oversampling**: images containing the minority class (crop) are duplicated (with their labels) at a calculated multiplier to bring the effective class ratio closer to parity, rather than naively oversampling the whole dataset.

**3. Model training**
- `YOLOv8s`, trained at 800px input resolution for higher-fidelity small-object detection.
- Augmentation: mosaic, mixup, HSV jitter, rotation, horizontal flip.
- Early stopping via patience, with Colab-memory-aware batch sizing.

**4. Evaluation**
- Training curves (box loss, mAP) plotted per epoch from the Ultralytics results log.
- Confusion matrix generated on the validation split.
- A held-out "blind test" pass on completely unseen images, with visualized predictions and an auto-generated evaluation summary (metrics, bottlenecks, and suggested next steps).

## Tech Stack

- Python, [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- pandas, matplotlib, seaborn (metrics & visualization)
- Google Colab (GPU training environment)

## Repository Structure

```
.
├── weed_crop_detection_yolov8.ipynb   # Main notebook: data prep -> train -> evaluate -> blind test
├── requirements.txt
└── README.md
```

> Note: the notebook expects a YOLO-format dataset (`images/` + `labels/`) mounted from Google Drive, with paths set near the top of the first cell. Update `DRIVE_TRAIN` / `DRIVE_TEST` to point at your own dataset location before running.

## Running it

1. Open the notebook in Google Colab (or a local Jupyter environment with a CUDA GPU).
2. Install dependencies: `pip install -r requirements.txt`
3. Update the dataset paths in the first cell to point to your own train/test folders.
4. Run the cells in order: data prep → training → training curves/confusion matrix → blind test inference.

## Status & Next Steps

This is an active/iterative project rather than a finished product. Current known limitations and planned improvements (also logged automatically at the end of the notebook run):

- The model still struggles with occlusion between plant texture/grass and the target classes.
- The minority (crop) class remains harder to detect reliably than the majority (weed) class despite oversampling — next step is exploring focal loss / better augmentation targeted at the minority class instead of pure duplication.
- Planned move from bounding-box detection (YOLOv8) to **instance segmentation** (YOLOv8-Seg) for pixel-accurate masks, which should also make the class-imbalance problem easier to reason about.
- More training data for the crop class would likely help more than further architecture tuning at this point.

## License

MIT — see [LICENSE](LICENSE).
