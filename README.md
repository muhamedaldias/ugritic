<div align="center">
  <img src="docs/assets/banner.svg" alt="Ugritic — Ugaritic Cuneiform OCR" width="100%" />
</div>

<div align="center">

![Task](https://img.shields.io/badge/Task-Object%20Detection-8B5E34?style=flat-square)
![Model](https://img.shields.io/badge/Model-YOLO26m%20%C2%B7%20Ultralytics%208.4.146-2B1B12?style=flat-square)
![Runtime](https://img.shields.io/badge/Runtime-LiteRT%20%C2%B7%20fp32%20%C2%B7%2078%20MiB-D08A4E?style=flat-square)
![App](https://img.shields.io/badge/App-Flutter%20%C2%B7%20Android%20%C2%B7%20offline-0F766E?style=flat-square&logo=flutter&logoColor=white)
![Signs](https://img.shields.io/badge/Signs-30%20classes-8B5E34?style=flat-square)
![Status](https://img.shields.io/badge/Status-research%20prototype-B4553B?style=flat-square)

**An end-to-end, offline OCR system for Ugaritic cuneiform** — a YOLO26m detector finds the 30 alphabetic signs, a pure-Dart pipeline rebuilds lines and words, and a Flutter app renders boxes, transliteration, Unicode text and a word-by-word English gloss, entirely on-device.

</div>

---

## Table of Contents

- [Overview](#overview)
- [Highlights](#highlights)
- [System Architecture](#system-architecture)
- [The Ugaritic Sign Inventory](#the-ugaritic-sign-inventory)
- [How It Works](#how-it-works)
- [Results](#results)
- [Android App (Ugritic)](#android-app-ugritic)
- [Repository Map](#repository-map)
- [Getting Started](#getting-started)
- [Dataset at a Glance](#dataset-at-a-glance)
- [Model & Release Artifacts](#model--release-artifacts)
- [Known Issues & Limitations](#known-issues--limitations)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Overview

**Ugritic** is a research prototype that reads Ugaritic cuneiform tablets from a photograph. Ugaritic — the alphabetic cuneiform script of Bronze-Age Ugarit (Ras Shamra) — uses **30 signs** (27 consonants + 3 vowels, Unicode `U+10380`–`U+1039D`). Ugritic treats reading as a two-step problem:

1. **Detection & classification** — a single-shot object detector (YOLO26m, Ultralytics 8.4.146) finds every sign on a tablet and classifies it into one of the 30 classes.
2. **Text reconstruction** — a lightweight post-processing layer clusters boxes into lines, splits lines into words, maps signs to transliteration and Unicode, and attaches an approximate English gloss from a small built-in lexicon.

The model was trained in two stages: **pretraining on Neo-Assyrian cuneiform signs** (single generic `sign` class with on-the-fly synthetic page generation), then **fine-tuning on annotated Ugaritic tablets**. The trained network is exported to **LiteRT (TFLite, fp32)** and bundled inside an **offline Flutter Android app** that performs inference on CPU.

Everything here is the real artifact trail of the project: the Colab notebook that trained, evaluated and exported the model; the annotated dataset snapshot; the 22-page project report; and the shipped Android application. Metrics are reported **as recorded in the notebook logs**, alongside a clear list of known issues — see [Results](#results) and [Known Issues & Limitations](#known-issues--limitations).

**Built to improve with more data.** The current model is a working baseline trained on a small annotated snapshot. The training and inference pipeline is modular, so as more annotated Ugaritic tablets become available, the detector can be retrained or fine-tuned on the expanded dataset and exported to LiteRT again — without architectural changes to the app.

| | |
|---|---|
| **Domain** | Ancient-language OCR · digital humanities · computer vision |
| **Script** | Ugaritic alphabet, 30 signs, `U+10380`–`U+1039D` |
| **Model** | YOLO26m fine-tune · fused: 130 layers · 20,372,582 params · 68.2 GFLOPs |
| **Runtime artifact** | `best.tflite` · 78.1 MiB (81,847,995 bytes) · fp32 · input `1×3×640×640` · output `1×34×8400` |
| **App** | Flutter Android (`Ugritic`, package `com.example.untitled3`) · LiteRT on CPU · no network at runtime |
| **Status** | Research prototype — see [Known Issues & Limitations](#known-issues--limitations) |

---

## Highlights

- **30-sign detector** — YOLO26m fine-tuned from a Neo-Assyrian sign-pretraining checkpoint on real Ugaritic tablet annotations.
- **On-device OCR post-processing** — pure-Dart pipeline: thresholds → line clustering → word segmentation → transliteration → Unicode → gloss.
- **Offline Android app** — camera or gallery input, LiteRT inference on CPU (`useGpu: false`), 35-second timeout, 500-item detection cap for dense tablets.
- **Transliteration, Unicode and gloss** — 30-class transliteration table (`a b g kh … s2`), Unicode output drawn with **Noto Sans Ugaritic**, and a **192-entry lexicon** with 4 proclitic glosses for word-by-word hints.
- **Full evaluation trail** — validation metrics, per-image external-test CER/WER, a greedy IoU ≥ 0.5 sign matcher, and a threshold-sweep / resolution spot check, all preserved in the notebook.
- **Balancing & auto-labelling experiments** — 180 copy-paste composites for class balance and a 26-image pseudo-labelling pass are documented in the notebook for future work.
- **Self-contained documentation** — dataset audit, model card, architecture notes and checksums in [`docs/`](docs/).

---

## System Architecture

```mermaid
flowchart LR
    subgraph TRAIN["Training · Google Colab (T4)"]
        direction LR
        A["Neo-Assyrian sign images<br/>single class: sign"] --> B["Synthetic page generation<br/>+ YOLO26m pretraining"]
        B --> C["phase_pretrain_wedge_v1-2<br/>best.pt · 10 logged epochs"]
        D["Ugaritic tablets + YOLO labels<br/>80 pairs → 68 train / 12 val"] --> E["Fine-tune · 50 epochs<br/>imgsz 640 · batch 32"]
        C --> E
        E --> F["phase_final_finetune<br/>best.pt"]
        F --> G["LiteRT export<br/>best.tflite · 78.1 MiB · fp32"]
    end

    subgraph APP["Android app · Flutter (offline)"]
        direction LR
        H["Camera / gallery image"] --> I["normalizeImageForInference<br/>EXIF bake · ≤ 1600 px · JPEG q92"]
        I --> J["LiteRT inference · 640×640<br/>YOLO26m · 30 classes · CPU"]
        J --> K["resolveClassIndex<br/>label string → class 0–29"]
        K --> L["clusterLines<br/>0.6 × median height"]
        L --> M["segmentWords<br/>gap > 1.2 × average width"]
        M --> N["Transliteration + Unicode<br/>U+10380 … U+1039D"]
        N --> O["Word-by-word gloss<br/>192-entry lexicon + 4 proclitics"]
    end

    G -. "bundled model asset · 81,847,995 bytes" .-> J

    classDef clay fill:#8B5E34,stroke:#5A3A1E,color:#FFF7EC
    classDef sand fill:#F3E4D2,stroke:#C9A27A,color:#2B1B10
    classDef accent fill:#B4553B,stroke:#7E3626,color:#FFF7EC
    class A,B,D,F,H,I,K,L,M,N,O sand
    class C,E clay
    class G,J accent
```

| Layer | Where it lives | Notes |
|---|---|---|
| Data & labels | `images/`, `label/`, notebook cells 15–19, 25–30 | YOLO `class xc yc w h` (normalised) + 2 Roboflow-style JSON exports |
| Pretraining | Notebook cells 42–49 (label generation), report §method | Neo-Assyrian signs, single `sign` class, on-the-fly synthetic pages |
| Fine-tuning | Notebook cell 20 (recorded), cell 32 (unexecuted variant) | Ugaritic, 30 classes, `imgsz=640` |
| Evaluation | Notebook cells 35–40, 56–58, 63 | Validation + external test (CER/WER, sign P/R/F1) |
| Export | Notebook cell 50 | `model.export(format="tflite", imgsz=640)` → LiteRT via `litert-torch 0.9.4` |
| Demo | Notebook cell 41 | Gradio interface with confidence / IoU sliders (temporary share link) |
| Mobile app | `Ugritic.apk` (not tracked, see below) | Flutter + `ultralytics_yolo`, same post-processing in Dart |

---

## The Ugaritic Sign Inventory

All 30 classes are indexed `0–29` and mapped to `U+10380 + class_index`; the order is shared by `label/classes.txt`, the notebook constants and the app's `kClassOrder`. Transliteration follows the project's ASCII convention (`H T S Z s2` for `ḥ ṯ ṣ ẓ š₂`-type distinctions used by the model).

<details>
<summary><strong>Full sign table — classes, Unicode code points, transliteration and paired annotation counts</strong></summary>

<br/>

| # | Sign | Unicode | Class name | Translit | Paired boxes |
|---:|:---:|:---:|---|:---:|---:|
| 0 | 𐎀 | `U+10380` | ALPA | `a` | 289 |
| 1 | 𐎁 | `U+10381` | BETA | `b` | 311 |
| 2 | 𐎂 | `U+10382` | GAMLA | `g` | 285 |
| 3 | 𐎃 | `U+10383` | KHA | `kh` | 125 |
| 4 | 𐎄 | `U+10384` | DELTA | `d` | 171 |
| 5 | 𐎅 | `U+10385` | HO | `h` | 171 |
| 6 | 𐎆 | `U+10386` | WO | `w` | 58 |
| 7 | 𐎇 | `U+10387` | ZETA | `z` | 65 |
| 8 | 𐎈 | `U+10388` | HOTA | `H` | 143 |
| 9 | 𐎉 | `U+10389` | TET | `T` | 86 |
| 10 | 𐎊 | `U+1038A` | YOD | `y` | 562 |
| 11 | 𐎋 | `U+1038B` | KAF | `k` | 253 |
| 12 | 𐎌 | `U+1038C` | SHIN | `sh` | 168 |
| 13 | 𐎍 | `U+1038D` | LAMDA | `l` | 593 |
| 14 | 𐎎 | `U+1038E` | MEM | `m` | 216 |
| 15 | 𐎏 | `U+1038F` | DHAL | `dh` | 25 |
| 16 | 𐎐 | `U+10390` | NUN | `n` | 460 |
| 17 | 𐎑 | `U+10391` | ZU | `Z` | 13 |
| 18 | 𐎒 | `U+10392` | SAMKA | `s` | 39 |
| 19 | 𐎓 | `U+10393` | AIN | `'` | 127 |
| 20 | 𐎔 | `U+10394` | PU | `p` | 136 |
| 21 | 𐎕 | `U+10395` | SADE | `S` | 222 |
| 22 | 𐎖 | `U+10396` | QOPA | `q` | 174 |
| 23 | 𐎗 | `U+10397` | RASHA | `r` | 370 |
| 24 | 𐎘 | `U+10398` | THANNA | `th` | 10 |
| 25 | 𐎙 | `U+10399` | GHAIN | `gh` | 20 |
| 26 | 𐎚 | `U+1039A` | TO | `t` | 527 |
| 27 | 𐎛 | `U+1039B` | I | `i` | 89 |
| 28 | 𐎜 | `U+1039C` | U | `u` | 28 |
| 29 | 𐎝 | `U+1039D` | SSU | `s2` | 11 |

<sub>Counts = sign boxes in the 127 image–label pairs that currently exist in this snapshot (5,747 boxes total). The Sign column needs a font with Ugaritic coverage (e.g., Noto Sans Ugaritic); the code points are authoritative. Full inventory with shares and per-class totals: [`docs/DATASET.md`](docs/DATASET.md#class-inventory-and-balance).</sub>

</details>

---

## How It Works

### 1. Data & annotation

- **Format** — YOLO detection labels: one box per line as `class x_center y_center width height`, normalised to `[0, 1]`, classes `0–29`.
- **Class list** — `label/classes.txt` (30 Ugaritic glyphs, one per line), mirrored in notebook cell 19 (`U10380`…`U1039D`) and `CLASS_NAMES` in cell 36.
- **JSON exports** — two Roboflow-style files (`label/0000609230_OG.json`, `label/Baal_epic_mp3h8964.json`) store pixel-space boxes with the Ugaritic glyph as the label; both images already have YOLO `.txt` labels too.
- **Recorded split** — notebook cell 19 intersects image and label stems, shuffles with seed `7`, and holds out `max(2, round(0.15 × n))` images for validation. For the 80 pairs present at that time this produced **68 train / 12 val**.
- The snapshot's current state (184 images, 127 valid pairs, mixed leftover files) is audited in [Dataset at a Glance](#dataset-at-a-glance) and [`docs/DATASET.md`](docs/DATASET.md).

### 2. Stage 1 — Cuneiform sign pretraining (Neo-Assyrian)

| | |
|---|---|
| Base architecture | YOLO26m (Ultralytics), single class `sign` |
| Data source | Neo-Assyrian sign annotations from CDLI SAA volumes — notebook collections: `saa01, saa05, saa06, saa08, saa09, saa10, saa13, saa16, train, test` |
| Raw label space | 20,026 segments · 11,192 boxes · 10,706 merged rows · **286 distinct sign labels** (`mzl_label`); 109 label files were written after fixing Drive write failures |
| Synthetic pages | Generated on the fly: 6,000 train + 400 val images per epoch (per report) |
| Schedule (report) | 40 epochs planned · batch 16 · AdamW |
| Outcome (report) | Stopped around epoch 9 once validation saturated at **mAP50 = 0.99 · mAP50-95 = 0.712** |
| Checkpoint used | `runs_local/phase_pretrain_wedge_v1-2/weights/best.pt` — **10 epochs logged** in the notebook (cell 18) |

The idea is transfer learning across cuneiform traditions: wedge shapes and sign segmentation learned on Neo-Assyrian material give the detector a head start before it ever sees Ugaritic.

### 3. Stage 2 — Fine-tuning on Ugaritic tablets (recorded run)

| Setting | Value (notebook cell 20) |
|---|---|
| Base checkpoint | `phase_pretrain_wedge_v1-2/weights/best.pt` |
| Train / val | **68 / 12** images (80 pairs; 454 validation instances) |
| Epochs | **50** — completed in 0.113 h (≈ 6.8 min) on a Colab T4 |
| Image size / batch | 640 / 32 |
| Optimizer | AdamW (per report) · `lr0=0.0003`, `lrf=0.01`, `warmup_epochs=3.0` |
| Regularisation | `patience=15` (early stopping) |
| Augmentation | `mosaic=1.0`, `close_mosaic=8`, `mixup=0.2`, `cutmix=0.15`, HSV `(0.02, 0.6, 0.35)`, `degrees=8`, `translate=0.08`, `scale=0.3`, `shear=2.0`, `perspective=0.0003`, **`fliplr=0.5`**, `flipud=0.0` |
| Output | `runs_local/phase_final_finetune` |

> [!WARNING]
> **`fliplr=0.5` is a defect for cuneiform.** Horizontal mirroring changes sign identity; augmentation should use `fliplr=0.0` (and any rotation/mirroring must respect sign orientation). The recorded run still used `0.5` — see [Known Issues](#known-issues--limitations).

### 4. Stage 3 — Copy-paste augmentation (exploratory)

Notebook cells 25–30 implement a balancing experiment:

- crop glyphs from real labelled images with `CROP_PAD = 4` px;
- sample classes with inverse-frequency weights to counter the 59 : 1 skew;
- compose **180 synthetic training images** (4–10 signs per image, scale 0.8–1.3, random horizontal flip, non-overlapping placement);
- merge the composites into `train_merged` and build `real_finetune.yaml` for a second fine-tune (`batch=8`, cell 32).

Cell 32 has **no saved output** in the notebook, so the notebook does not demonstrate that this re-train executed. The exported weights come from `phase_final_finetune/weights/best.pt` — the directory written by the recorded Stage 2 run.

### 5. Stage 4 — Export to LiteRT (TFLite)

Cell 50 runs `model.export(format="tflite", imgsz=640)`. Ultralytics 8.4.83+ deprecates the `tflite` format name in favour of the unified **LiteRT** exporter, so the conversion ran through `litert-torch 0.9.4` / `ai-edge-litert 2.2.0` on Python 3.13.15 (Colab), taking ≈ 30 s.

| Property | Value |
|---|---|
| Model summary (fused) | **130 layers · 20,372,582 parameters · 68.2 GFLOPs** |
| Input | `(1, 3, 640, 640)` float32, BCHW |
| Output | `(1, 34, 8400)` — 4 box coordinates + 30 class scores over 8,400 anchors |
| Artifact | `best.tflite` · **78.1 MiB (81,847,995 bytes)** |
| Precision | float32 (≈ 4 bytes × 20.46 M parameters — no quantisation) |
| Labels | **None embedded** — class names live in the notebook / app code; the file contains no `ALPA`/`U10380` strings |
| SHA-256 | `8e66474100e4c8fb43d4ff59083d9de35e2fa1941b1fd716e91e5b57733459ce` |

### 6. Stage 5 — On-device text reconstruction (Dart)

The Android app re-implements the text layer in pure Dart (`lib/ugaritic_pipeline.dart` and `lib/main.dart`):

```dart
// Simplified from the shipped app (recovered from the debug APK)
final boxes = await yolo.predict(bytes, confidence, iou)
    .timeout(const Duration(seconds: 35));
// raw['detections'] / raw['boxes'] → SignDetection(classIndex, confidence, xc, yc, w, h)
final lines  = clusterLines(detections, yThresholdRatio: 0.6);
final words  = segmentWords(lines, gapRatio: 1.2);
final result = buildOcrText(words); // transliteration, Unicode, gloss, coverage
```

- **Image normalisation** (`normalizeImageForInference`, `kMaxInferenceEdge = 1600`): decode → bake EXIF orientation → downscale longest edge to ≤ 1600 px → re-encode JPEG at quality 92 (returns the original bytes on failure).
- **Inference**: `ultralytics_yolo` with `YOLOTask.detect`, `useGpu: false` (CPU-only, to avoid GPU-delegate stalls/OOM seen on mid-range phones, notably Mali), `numItemsThreshold: 500` (training labels reach 496 signs on one tablet), model loaded after the first frame (≈ 81 MB asset).
- **Class resolution** (`resolveClassIndex`): name-first — accepts `ALPA`, `U10380`, `U+10380`, `10380`, `class N` or a plain number — because `ultralytics_yolo 0.6.14` on Android returns only the label string (`box.cls`) while its Dart side defaults `classIndex` to 0. Numeric keys (`classIndex`, `classIdx`, `class_index`, `clsId`, `classId`) are kept as fallbacks.
- **Reading order**: left-to-right (Ugaritic writing direction); lines are clustered by vertical centre with threshold `0.6 × median box height`; a word break is inserted when the horizontal gap exceeds `1.2 × average box width`.
- **Gloss** (`glossForTokens`): exact lookup in the 192-entry `kUgariticLexicon` (keys are hyphen-joined transliterations such as `b-'-l` → “lord; Baal”, `sh-m-m` → “sky, heavens”, `m-y-m` → “water”); otherwise proclitic splitting (`w` and · `l` to/for · `b` in/with · `k` like/as) and suffix/stem heuristics look for a known stem and restore the affix meaning. Unknown words are shown as `[?]` and counted in the coverage indicator.
- **Default thresholds**: app `confidence = 0.25`, `IoU = 0.5` (sliders: 0.05–0.9 and 0.1–0.9). The notebook's evaluation defaults are `confidence = 0.15`, `IoU = 0.5`, `imgsz = 640` — keep this difference in mind when comparing numbers.

---

## Results

All numbers below are taken from the saved notebook outputs (cells 20 and 57–58).

### Validation — recorded fine-tune

*Cell 20 · `best.pt` · 12 validation images / 454 instances · `imgsz=640` · Ultralytics validation*

| Precision | Recall | mAP@50 | mAP@50-95 |
|---:|---:|---:|---:|
| **0.697** | **0.378** | **0.412** | **0.241** |

### External test — 15 matched images

*Cells 57–58 · `last.pt` · `conf=0.15` · `IoU=0.5` · `imgsz=640` · greedy matching with IoU ≥ 0.5 **and** exact class*

| TP | FP | FN | Precision | Recall | F1 | CER | WER |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 195 | 452 | 521 | **0.301** | **0.272** | **0.286** | **0.860** | **1.115** |

- **CER distribution** (15 images): mean 1.972 · median **1.229** · min 0.611 · max 5.667.
- **WER distribution** (15 images): mean 2.016 · median **1.286** · min 0.600 · max 8.000.
- CER/WER are computed on the reconstructed text strings (Unicode signs joined inside lines and `' / '` between lines for transliteration) — layout mistakes therefore show up as text errors.

![External test CER per image](docs/assets/external-cer.svg)

**What the numbers say**

- **Dense tablets are the dominant failure mode.** `P1180250…` (496 ground-truth signs) produced 228 boxes: 55 TP, 441 FN, CER 0.703. Recall collapses when signs are small and crowded — 640 px input without tiling is the likely bottleneck.
- **Sparse or small images over-detect.** `0000404981_OG` (4 ground-truth signs) received 28 predictions (CER 5.67); `0000404993_OG` (4 GT) received 23 predictions (CER 4.86). CER above 1.0 means insertions exceed the reference length.
- **Higher resolution helps in spot checks.** Cell 63 reports 72 detections at `imgsz=1280` on a sample (vs. fewer at 640), but the app and default evaluation still run at 640.
- **Treat the absolute numbers as preliminary:** the validation set is 12 images (454 boxes) and the external test is 15 images.

### Report vs. notebook vs. snapshot — reproducibility notes

| Item | `Report.pdf` | Notebook + snapshot (verified) |
|---|---|---|
| Labelled images | 153 — 140 dev (119 train + 21 val) + 13 external test | `label/` contains **153 `.txt` files** — but only **138** are valid Ugaritic YOLO labels and **127** pair with an image; the 153 figure matches the raw `.txt` count |
| Validation set | 21 images | **12 images / 454 instances** in the recorded run (cell 20) |
| External test | 13 images · Precision ≈ 0.27 · CER 0.81–1.35 | **15 matched pairs** (from 21 images / 29 labels) · P 0.301 · CER 0.860 · evaluated with **`last.pt`** |
| Validation metrics | P 0.697 · R 0.378 · mAP50 0.412 · mAP50-95 0.241 | Matches the recorded output exactly |
| Detector size | 280 layers · 21,819,148 params · 75.2 GFLOPs | Unfused nominal spec; the fused export summary reads **130 layers · 20,372,582 params · 68.2 GFLOPs** |
| Fine-tune batching | 32 → 16 → 8 (CUDA OOM) | Recorded run uses `batch=32`; the unexecuted cell 32 uses `batch=8` |

**Evaluation set caveat.** The external-test folders `/content/gg` (21 images) and `/content/cg` (29 labels) are Colab-local and not part of this snapshot. Cell 59 records the test images as `1000 × 750`, whereas the same-named images in `images/` are larger (e.g., `1500 × 1125`). The exact external-test set therefore cannot be reconstructed bit-for-bit from this repository, and 14 of the 15 evaluated stems have labels in `label/` — overlap with training data cannot be ruled out.

---

## Android App (Ugritic)

| Property | Value |
|---|---|
| App label | **Ugritic** |
| Package | `com.example.untitled3` (launcher: `com.example.untitled3.MainActivity`) |
| Version | 1.0.0 (versionCode 1) |
| SDK | minSdk 24 (Android 7.0) · targetSdk 36 · compileSdk 36 |
| Build type | **Debug** — `application-debuggable` is set; Dart source is readable in `kernel_blob.bin` |
| APK size | **253.4 MiB** (265,676,497 bytes) |
| Native ABIs | `arm64-v8a`, `armeabi-v7a`, `x86_64` — only `arm64-v8a` packages `libflutter.so`; the other ABIs carry LiteRT/helper libraries only |
| Model asset | `assets/flutter_assets/assets/models/best.tflite` — 81,847,995 bytes, SHA-256 identical to `model/best_tflite_archive/best.tflite` |
| Runtime | LiteRT via `ultralytics_yolo` · CPU (`useGpu: false`) · 35 s timeout · 500 detections max |
| Permissions | `INTERNET`, `CAMERA`, `FOREGROUND_SERVICE`, `FOREGROUND_SERVICE_DATA_SYNC`, `WAKE_LOCK`, `ACCESS_NETWORK_STATE`, `RECEIVE_BOOT_COMPLETED`, `DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION` |
| Fonts | `NotoSansUgaritic-Regular.ttf` (53,244 bytes) + Material Icons |
| Source coordinates | `C:/Users/Eng-m/StudioProjects/untitled3/` · `lib/main.dart`, `lib/ugaritic_pipeline.dart` · package `ugaritic_ocr_app` |
| Theme | Material 3 · seed colour `0xFF8B5E34` (clay copper) |

**In the app you can:**

1. Pick a tablet photo from the **camera** or **gallery** (`imageQuality: 95`); the image is normalised before display and inference.
2. See **detection overlays** — red boxes (`0xFFE53935`) with transliteration labels drawn by a `CustomPainter`.
3. Tune **Confidence** and **IoU** sliders and tap **Re-run detection**.
4. Read the results:
   - `Detected signs: N`
   - **Transliteration** (selectable text, lines separated by ` / `)
   - **Ugaritic Unicode text** — rendered at 22 px with Noto Sans Ugaritic
   - **English translation (word-by-word)** — per-line chips `translit gloss`, `[?]` for unknown words, and a coverage counter (`X/Y words recognized`)
5. The screen carries the disclaimer *“approximate gloss, not full grammar”* — the lexicon is 192 entries plus clitics, not a translation engine.

> [!NOTE]
> **Not included in this repository:** the Flutter project sources (`pubspec.yaml`, `lib/`, `android/`), the debug APK and the model files. The APK is a debug build whose `kernel_blob.bin` embeds the Dart source as strings — that is how the pipeline above was documented. See [Model & Release Artifacts](#model--release-artifacts). The Gradio demo (cell 41) used a temporary `gradio.live` share link and is not hosted.

---

## Repository Map

```text
ugritic/
├── Code/
│   ├── Untitled0.ipynb        # Original Colab notebook (64 cells, T4 GPU) — training, evaluation, export, demo
│   └── requirements.txt       # Python stack recorded in the run logs
├── docs/
│   ├── ARCHITECTURE.md        # Notebook cell map, training/export details, on-device Dart pipeline
│   ├── DATASET.md             # Snapshot inventory, label audit, class balance, duplicate list
│   ├── MODEL_CARD.md          # Intended use, metrics, limitations, checksums
│   └── assets/                # Banner + SVG figures used in these docs
├── images/                    # 184 tablet photographs (.JPG)
├── label/                     # 153 .txt + 2 .json annotations (audited in docs/DATASET.md)
├── Report.pdf                 # 22-page project report (Arabic, original)
├── .gitattributes
├── .gitignore                 # Excludes model/ and *.apk
└── README.md
```

**Not tracked here (kept in the original project folder):** `model/` (`best.tflite` + archive zip) and `Ugritic.apk` — see [Model & Release Artifacts](#model--release-artifacts).

---

## Getting Started

### Prerequisites

- **Notebook**: a Google Colab runtime (T4 GPU was used) or a local Python environment with CUDA; dependencies are listed in [`Code/requirements.txt`](Code/requirements.txt) (recorded: Python 3.13.15, `torch 2.11.0+cu128`, `ultralytics 8.4.146`, `litert-torch 0.9.4`, `ai-edge-litert 2.2.0`).
- **Android app**: the shipped APK is not in this repository; the Flutter source project is not part of this snapshot.

### Run the notebook (Google Colab)

1. Open `Code/Untitled0.ipynb` in Colab with a GPU runtime.
2. Install dependencies: `pip install -r Code/requirements.txt` (the notebook also runs inline `!pip install ultralytics` and `!pip install gradio` cells).
3. Put the dataset where the notebook expects it:

   | Notebook path | Repository source |
   |---|---|
   | `/content/label/images` | `images/` |
   | `/content/label/label` | `label/` |

4. The notebook reads and writes Google Drive under `/content/drive/MyDrive/ugaritic_ocr3` (referenced through a shortcut id `1nlvRi4biUp5-HijrSdnOhQAT6qFU6bfC`). Edit those paths (or mount your own Drive) before running; the pretraining checkpoint `phase_pretrain_wedge_v1-2/weights/best.pt` is expected there.
5. **Cells 15–20** — pairing, split (`seed=7`, 15 % val) and fine-tuning → `runs_local/phase_final_finetune/weights/best.pt`.
6. **Cell 50** — export to LiteRT/TFLite → `best.tflite` (expected: 78.1 MiB, input `1×3×640×640`, output `1×34×8400`).
7. **Cells 35–41** — detection, line/word reconstruction, CER/WER evaluation and the Gradio demo.
8. **Cells 42–49** — Neo-Assyrian pretraining label generation; **cells 52–58** — pseudo-labelling and external evaluation.

> [!IMPORTANT]
> Cells **0–14** belong to an earlier, abandoned **Hangul** dataset experiment (YOLO11n, 21,487 train images) and are unrelated to Ugritic; the Ugaritic workflow starts at the `#final` marker in cell 14. The notebook is preserved exactly as executed, including failed cells (`NameError`, `FileNotFoundError`, `TypeError`) and duplicated cells (57 = 58). See [Known Issues](#known-issues--limitations).

---

## Dataset at a Glance

| Metric | Count |
|---|---:|
| Images in `images/` | **184** JPEG (`.JPG` 102 · `.jpg` 82) · ~118.9 MiB · 60 distinct resolutions · 8 byte-identical duplicate copies |
| Files in `label/` | **153** `.txt` + **2** `.json` |
| Valid Ugaritic YOLO label files (classes 0–29) | **138** · 6,161 boxes |
| …paired with an existing image | **127** files · **5,747** boxes |
| …without an image (orphan labels) | 11 files · 414 boxes |
| Empty `.txt` files | 6 (5 have an image, 1 is orphan) |
| Neo-Assyrian label files mixed in (class ids up to 277) | 6 |
| Class-list text files (`classes.txt`, `classes (2).txt`, `ugaritic_symbols_classes.txt`) | 3 |
| Roboflow-style JSON exports | 2 · `0000609230_OG.json` (19 annotations) · `Baal_epic_mp3h8964.json` (57 annotations) |
| Images without a valid paired Ugaritic label | **57** (46 no `.txt` · 5 empty `.txt` · 6 Neo-Assyrian `.txt`) |
| Class balance (paired subset) | **59 : 1** — LAMDA 593 vs THANNA 10 |

![Paired sign instances by class](docs/assets/class-distribution.svg)

The snapshot is an as-is research folder and **has not been cleaned**: Neo-Assyrian label files, class lists, duplicates, orphan labels and empty files are still mixed in. Before any retraining, read the full audit and cleanup checklist in [`docs/DATASET.md`](docs/DATASET.md).

---

## Model & Release Artifacts

These binary artifacts belong to the project but are **not tracked in this repository**. Checksums are listed so any copy can be verified.

| Artifact | Size | SHA-256 | In repo? |
|---|---:|---|---|
| `model/best_tflite_archive/best.tflite` — YOLO26m LiteRT, fp32 | 81,847,995 B (78.1 MiB) | `8e66474100e4c8fb43d4ff59083d9de35e2fa1941b1fd716e91e5b57733459ce` | No — model weights, excluded from the repository |
| `model/best_tflite_archive.zip` — archive containing only `best.tflite` | 68,716,720 B (65.5 MiB) | `2166ea608ac40ab267c88f3dfc1bab749a34506cfc86d27754c4aa1de611879c` | No — model weights |
| `Ugritic.apk` — Flutter Android app (embeds the model asset) | 265,676,497 B (253.4 MiB) | `0980462e9d6c2ca7bfe40f1368f8310e6fdff3c5daee9620ea943fe5031ffad4` | No — exceeds GitHub's 100 MB file limit and embeds the model |
| `Report.pdf` — project report (Arabic, 22 pages) | 2,097,387 B | `a28607865e10dca41fbd77164a2d89abbcf29d5cf1b1f731ea5ef931c61bfc1e` | **Yes** |
| `Code/Untitled0.ipynb` — Colab notebook | 2,168,262 B | `cd23b1be9892b59f0ecf1d7ab3b172b23d4774117bbb976a79131291c52543fc` | **Yes** |

**Why the model and APK are not here**

- The trained weights are excluded from the repository by project decision.
- GitHub blocks individual files larger than 100 MB, which rules out the 253 MiB APK; it also embeds the 78.1 MiB model asset. If a binary download is needed, use a GitHub Release asset or an external drive link pointing at the original files.

**Verify a copy**

```bash
sha256sum best.tflite
# expected: 8e66474100e4c8fb43d4ff59083d9de35e2fa1941b1fd716e91e5b57733459ce
```

**Release-build checklist for the app** (from the APK inspection): build in release mode with `--split-per-abi` and release signing, replace `com.example.untitled3`, remove unneeded permissions (`INTERNET`, `ACCESS_NETWORK_STATE`, `RECEIVE_BOOT_COMPLETED`, `WAKE_LOCK`), and embed class names / metadata alongside the model.

---

## Known Issues & Limitations

### Scientific & evaluation

- **Small validation set** — 12 images / 454 instances; the recorded metrics are indicative only, not a stable benchmark.
- **External test details** — evaluated with `last.pt` (not `best.pt`), at `conf=0.15` (app default is `0.25`), on 15 matched pairs from Colab-local folders that are not included.
- **Possible train/test overlap** — 14 of the 15 external-test stems have matching labels and larger images in this snapshot's `images/`; the test set cannot be reconstructed bit-for-bit, so leakage cannot be ruled out.
- **Inappropriate mirror augmentation** — the recorded fine-tune used `fliplr=0.5`, which mirrors cuneiform signs horizontally. Use `fliplr=0.0` for signs.
- **Unexecuted re-train** — cell 32 (copy-paste-merged fine-tune, `batch=8`) has no saved output; exported weights trace to the Stage 2 run. Pseudo-labels from cells 52–53 (26 images, 151 boxes, 6 images with no detections) stayed in a separate Colab folder and are not in this snapshot.
- **Dense tablets fail** — 496-sign tablet returned 55 TP / 441 FN; 640 px input without tiling is the likely cause.
- **Lexicon is a hint, not a translation** — 192 entries + 4 proclitic glosses and simple heuristics; outputs are ASCII transliteration convention (`H T S Z s2`), not academic diacritic transliteration, and there is no grammar model.
- **Report vs. notebook discrepancies** — the report lists 153 labelled images, 21 validation images and 13 test images with slightly different test metrics; see [Report vs. notebook vs. snapshot](#report-vs-notebook-vs-snapshot--reproducibility-notes).

### Dataset hygiene

- 57 images have no valid Ugaritic label (46 have no `.txt`, 5 have empty `.txt`, 6 have Neo-Assyrian `.txt` with class ids up to 277).
- 11 valid Ugaritic label files have no matching image; 6 `.txt` files are empty; 3 class-list `.txt` files and 6 Neo-Assyrian label files sit inside `label/`.
- 8 byte-identical image copies (`- Copy` / `(1)` suffixes); two JSON exports duplicate images that already have `.txt` labels.
- Class imbalance ≈ 59 : 1 (LAMDA 593 vs THANNA 10 in the paired subset).
- Image provenance and licensing are not documented in the repository.

### Engineering & deployment

- **Debug APK** — `application-debuggable`, package `com.example.untitled3`, 253.4 MiB, three ABIs (only `arm64-v8a` ships `libflutter.so`), Dart source readable in `kernel_blob.bin`.
- **Unnecessary permissions** — `INTERNET`, `ACCESS_NETWORK_STATE`, `RECEIVE_BOOT_COMPLETED`, `WAKE_LOCK` are declared even though the OCR path is offline.
- **Model size / speed** — fp32 LiteRT, 78.1 MiB, no quantisation evaluated; CPU-only inference with a 35 s timeout.
- **No embedded model metadata** — TFLite contains no label names; class order is duplicated across notebook and app code, and the app works around an `ultralytics_yolo 0.6.14` `classIndex` quirk.
- **Flutter sources missing** — the Flutter project (`pubspec.yaml`, `lib/`, `android/`) is not part of this snapshot; only the APK and its recoverable Dart strings are available.
- **Notebook hygiene** — abandoned Hangul experiment (cells 0–14), hardcoded `/content` and Google Drive paths, duplicate cells (57 = 58), failed cells (21–24, 43–47, 60, 62), unexecuted cell 32.

---

## Roadmap

- [ ] **Clean the label directory** — move Neo-Assyrian (`> 29`) labels, class-list files and empty files out of `label/`; deduplicate images; publish an image ↔ label ↔ source manifest.
- [ ] **Leak-free splits** — split train/val/test by tablet, and hold out a final test set that never appears in `images/` used for training.
- [ ] **Fix augmentation** — set `fliplr=0.0` for signs, then re-run the copy-paste merge experiment and compare against the recorded baseline on the same split.
- [ ] **Dense-tablet inference** — evaluate `imgsz=960/1280` or tiled/sliced inference on tablets like `P1180250…`, and bring the best option into the app.
- [ ] **Class imbalance** — oversampling / weighted loss / copy-paste, with per-class precision and recall reported.
- [ ] **Quantisation** — export INT8/FP16 LiteRT, measure size, latency and accuracy trade-offs; benchmark a smaller YOLO26 variant.
- [ ] **Release app** — release build with `--split-per-abi`, proper `applicationId`, release signing, trimmed permissions, embedded class names/metadata.
- [ ] **Publish app sources & tests** — restore the Flutter project and add unit tests for `clusterLines`, `segmentWords`, `resolveClassIndex`, `glossForTokens`.
- [ ] **Lexicon & transliteration** — expand the lexicon or label glosses explicitly as hints; optionally export academic transliteration with diacritics.
- [ ] **Reconcile documentation** — update `Report.pdf` numbers to the notebook logs.

---

## Citation

```bibtex
@techreport{faisal2026ugritic,
  author      = {Faisal, Mohamed},
  title       = {Ugritic: An OCR System for the Ancient Ugaritic Language ---
                 From Visual Detection to Text Extraction using YOLO},
  year        = {2026},
  institution = {Technical report},
  note        = {22-page report (Arabic), included as Report.pdf in this repository}
}
```

---

## Acknowledgements

Ugritic builds on open-source work: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), Google **LiteRT / TFLite** (`litert-torch`, `ai-edge-litert`), [Flutter](https://flutter.dev), the `ultralytics_yolo` Flutter plugin, **Noto Sans Ugaritic**, and the Cuneiform Digital Library Initiative (CDLI) SAA volumes referenced by the notebook's Neo-Assyrian pretraining cells.

---

## License

No open-source license has been declared for this repository yet. The snapshot is shared for academic and research purposes; the tablet photographs, annotations and third-party data remain subject to their original rights and provenance. Please contact the author before redistribution or commercial use.
