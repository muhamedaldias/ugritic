# Model Card — Ugritic Sign Detector

## 1. Overview

| Field | Value |
|---|---|
| Task | Single-shot object detection / glyph classification of Ugaritic cuneiform signs |
| Architecture | Ultralytics **YOLO26m** |
| Fused export summary | 130 layers · **20,372,582** parameters · **68.2 GFLOPs** |
| Nominal (unfused) spec in report | 280 layers · 21,819,148 parameters · 75.2 GFLOPs |
| Classes | **30** Ugaritic signs, `0–29` ↔ `U+10380`–`U+1039D` |
| Input | `1 × 3 × 640 × 640` float32 |
| Output | `1 × 34 × 8,400` (4 box coordinates + 30 class scores) |
| Runtime format | LiteRT / TFLite, float32, **81,847,995 bytes (78.1 MiB)** |
| Embedded labels | None |
| Training framework | Ultralytics 8.4.146 · torch 2.11.0+cu128 · Python 3.13.15 |
| Export | `litert-torch 0.9.4` · `ai-edge-litert 2.2.0` · `litert-converter 0.4.0` |
| Status | Research prototype — retrainable and extensible as more annotated training data becomes available |

## 2. Training

### 2.1 Stage 1 — Neo-Assyrian pretraining (per report and notebook cells 42–49)

- **Base model:** YOLO26m, adapted to **one** generic class `sign`.
- **Data:** Neo-Assyrian sign annotations from CDLI SAA volumes — notebook
  collections `saa01, saa05, saa06, saa08, saa09, saa10, saa13, saa16,
  train, test`; 20,026 segments · 11,192 boxes · 10,706 merged rows ·
  **286 distinct sign labels** (`mzl_label`). 109 per-segment label files
  were generated in cell 48.
- **Synthetic pages:** generated on the fly, 6,000 train + 400 val per epoch
  (per report). The generator code itself is not present in
  `Code/Untitled0.ipynb`.
- **Schedule (report):** 40 epochs planned, batch 16, AdamW; stopped around
  epoch 9 when validation saturated at **mAP50 = 0.99 · mAP50-95 = 0.712**.
- **Logged checkpoint:** notebook cell 18 references
  `runs_local/phase_pretrain_wedge_v1-2/weights/best.pt` with **10 epochs**
  recorded.
- **Purpose:** transfer wedge shapes and sign segmentation from a related
  cuneiform tradition before fine-tuning on Ugaritic.

### 2.2 Stage 2 — Ugaritic fine-tuning (notebook cell 20, recorded)

| Setting | Value |
|---|---|
| Init | `phase_pretrain_wedge_v1-2/weights/best.pt` |
| Train / val | **68 / 12** images (from 80 pairs at the time, seed 7) |
| Validation instances | 454 boxes |
| Epochs | 50 (completed in 0.113 h ≈ 6.8 min, Colab T4) |
| Image size / batch | 640 / 32 |
| Workers | 2 |
| Optimizer | AdamW, `lr0=0.0003`, `lrf=0.01`, `warmup_epochs=3.0` |
| Early stopping | `patience=15` |
| Mosaic | 1.0, closed for last 8 epochs |
| Mixup / CutMix | 0.2 / 0.15 |
| Colour | hsv_h 0.02, hsv_s 0.6, hsv_v 0.35 |
| Geometry | degrees 8, translate 0.08, scale 0.3, shear 2.0, perspective 0.0003 |
| Flips | **`fliplr=0.5`**, `flipud=0.0` |
| Output dir | `runs_local/phase_final_finetune` |

> **Known defect:** `fliplr=0.5` mirrors cuneiform signs horizontally. Sign
> identity is orientation-dependent, so this augments the training data with
> invalid examples half the time. Future runs should set `fliplr=0.0`.

### 2.3 Stages not confirmed as executed

- **Copy-paste balanced retrain** (cell 32, `batch=8`, 180 synthetic images
  merged into `train_merged`, `fliplr=0.5`) has **no saved output**. The
  exported weights trace to the recorded Stage 2 run.
- **Pseudo-labelling** (cells 52–53) produced 151 boxes over 26 images
  (6 images with no detections); files lived in `/content/nn`, not in this
  repository.

## 3. Evaluation

### 3.1 Validation — recorded fine-tune (`best.pt`, cell 20)

Evaluated on **12 images / 454 instances**, `imgsz=640`, Ultralytics
validation:

| Precision | Recall | mAP@50 | mAP@50-95 |
|---:|---:|---:|---:|
| 0.697 | 0.378 | 0.412 | 0.241 |

### 3.2 External test (cells 57–58)

- **Weights:** `phase_final_finetune/weights/last.pt` (not `best.pt`).
- **Thresholds:** `conf=0.15`, `IoU=0.5`, `imgsz=640`.
- **Set:** 15 matched image–label pairs from Colab-local `/content/gg`
  (21 images) and `/content/cg` (29 labels). 6 images had no label and 14
  labels had no matching image per the notebook log.
- **Matching:** greedy one-to-one matching requiring **IoU ≥ 0.5 and exact
  class**.

| TP | FP | FN | Precision | Recall | F1 | CER | WER |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 195 | 452 | 521 | 0.3014 | 0.2723 | 0.2861 | **0.8598** | **1.1152** |

CER/WER distributions across the 15 images:

| Metric | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| CER | 1.9716 | 1.2286 | 0.6111 | 5.6667 |
| WER | 2.0162 | 1.2857 | 0.6000 | 8.0000 |

CER above 1.0 indicates that insertions exceed the reference length. The
per-image breakdown is plotted in the README (`docs/assets/external-cer.svg`).
The worst cases are small images that over-detect (4 GT signs → 28 or 23
predictions) and the densest tablet, `P1180250…` (496 GT signs → 228 boxes,
55 TP / 441 FN, CER 0.703).

### 3.3 Resolution spot check (cell 63)

`last.pt` at `imgsz=1280` produced **72 detections** on one sample, versus
fewer at 640. This is a single-image qualitative check, not a benchmark.

### 3.4 What these metrics do not establish

- **Tiny samples:** 12-image validation and 15-image external test; no
  confidence intervals, no per-class precision/recall.
- **External test cannot be reconstructed** bit-for-bit: test images were
  printed as 1000×750 while same-named images in `images/` are larger, and
  14 of the 15 stems have labels in `label/` — **train/test overlap cannot
  be ruled out**.
- **Report vs. notebook:** the report lists 21 validation and 13 test
  images with P ≈ 0.27 and CER 0.81–1.35; the notebook outputs are the
  source of truth for this card.
- **No quantised model, no latency benchmark on a real device** is recorded.

## 4. Intended use

**Suitable for**

- Research prototypes and educational demonstrations of cuneiform OCR.
- Assistive pre-annotation of Ugaritic sign boxes (human verification
  required).
- On-device experiments where connectivity is unavailable.

**Not suitable for**

- Scholarly epigraphy, editions, or publication-grade transliteration.
- Legal, heritage-damage, or commercial decisions without expert review.
- Any use claiming a full translation: the gloss layer is a 192-entry
  lexicon with simple clitic heuristics.

## 5. Limitations and biases

- **Class imbalance:** paired data is 59 : 1 (LAMDA 593 vs THANNA 10);
  six classes have fewer than 30 boxes, so recall on them is expected to be
  poor.
- **Dense tablets:** at 640 px input, signs on large crowded tablets are
  tiny; recall collapses (441 FN on `P1180250`). Tiling or higher input
  resolution is untested at scale.
- **Mirror augmentation:** the recorded run used `fliplr=0.5`, exposing the
  model to horizontally mirrored (invalid) signs.
- **Over-detection on sparse images:** insertions dominate CER on small
  panels.
- **Transliteration convention:** ASCII tokens (`H T S Z s2`) are not
  standard academic transliteration with diacritics.
- **Data hygiene:** the label folder mixes Neo-Assyrian labels, empty
  files, orphan labels, duplicate images and class lists (see
  [DATASET.md](DATASET.md)).
- **App packaging:** the shipped APK is a debug build (`application-debuggable`),
  retains source strings, uses the placeholder package
  `com.example.untitled3`, requests network/boot/wake permissions, and only
  `arm64-v8a` carries the Flutter engine.

## 6. Artifacts and checksums

These files belong to the project but are **not tracked** in this repository
(see `.gitignore`). Verify any copy before use.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `model/best_tflite_archive/best.tflite` | 81,847,995 | `8e66474100e4c8fb43d4ff59083d9de35e2fa1941b1fd716e91e5b57733459ce` |
| `model/best_tflite_archive.zip` | 68,716,720 | `2166ea608ac40ab267c88f3dfc1bab749a34506cfc86d27754c4aa1de611879c` |
| `Ugritic.apk` | 265,676,497 | `0980462e9d6c2ca7bfe40f1368f8310e6fdff3c5daee9620ea943fe5031ffad4` |

Tracked reference artifacts:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `Report.pdf` | 2,097,387 | `a28607865e10dca41fbd77164a2d89abbcf29d5cf1b1f731ea5ef931c61bfc1e` |
| `Code/Untitled0.ipynb` | 2,168,262 | `cd23b1be9892b59f0ecf1d7ab3b172b23d4774117bbb976a79131291c52543fc` |

The APK embeds an identical copy of `best.tflite` at
`assets/flutter_assets/assets/models/best.tflite`.

## 7. Improvement plan

The pipeline is built to be upgraded as more annotated Ugaritic training data becomes available; the steps below are the concrete next improvements.

1. Clean labels and deduplicate images; split by tablet.
2. Re-train with `fliplr=0.0` and report per-class metrics.
3. Evaluate tiled / higher-resolution inference for dense tablets.
4. Try INT8/FP16 LiteRT and a smaller YOLO26 variant; measure size, latency
   and accuracy on a real device.
5. Ship a signed release APK with embedded class metadata and minimal
   permissions.

## 8. References

- Ultralytics YOLO documentation — <https://docs.ultralytics.com>
- LiteRT (formerly TFLite) — <https://ai.google.dev/edge/litert>
- CDLI / SAA cuneiform data — <https://cdli.mpiwg-berlin.mpg.de>
- Unicode Ugaritic block `U+10380–U+1039F` — The Unicode Standard
