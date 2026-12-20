# Architecture

This document maps Ugritic end to end: the training notebook, the exported
LiteRT artifact, and the offline Dart/Flutter pipeline recovered from the
shipped APK. Every fact below comes from files in this repository or from
the notebook's own outputs; anything inferred is marked as such.

## 1. System overview

```mermaid
flowchart TB
    subgraph DATA["Data"]
        DS["images/ (184 JPG) + label/ (153 txt + 2 json)"]
        PAIR["127 valid image-label pairs · 5,747 boxes · 30 classes"]
        DS --> PAIR
    end

    subgraph PRETRAIN["Stage 1 · Neo-Assyrian pretraining (Colab)"]
        SAA["CDLI SAA segments (10 collections)<br/>10,706 merged rows · 286 sign labels"]
        SYN["On-the-fly synthetic pages<br/>6,000 train / 400 val per epoch"]
        Y26["YOLO26m · single class `sign`"]
        SAA --> SYN --> Y26
    end

    subgraph FINETUNE["Stage 2 · Ugaritic fine-tune (Colab)"]
        SPLIT["seed 7 · 68 train / 12 val"]
        FT["YOLO26m fine-tune · 50 epochs<br/>imgsz 640 · batch 32 · lr0 3e-4"]
        BEST["phase_final_finetune/weights/best.pt"]
        PAIR --> SPLIT --> FT --> BEST
    end

    subgraph EXPORT["Stage 3 · Export"]
        LITERT["best.tflite · 78.1 MiB · fp32<br/>input 1x3x640x640 → output 1x34x8400"]
    end

    subgraph PHONE["Stage 4 · Android app (offline)"]
        CAM["Camera / gallery"]
        NORM["normalizeImageForInference"]
        INF["LiteRT CPU inference"]
        IDX["resolveClassIndex"]
        LINE["clusterLines"]
        WORD["segmentWords"]
        TXT["Transliteration · Unicode · gloss"]
        CAM --> NORM --> INF --> IDX --> LINE --> WORD --> TXT
    end

    Y26 -->|"best.pt"| FT
    BEST --> LITERT
    LITERT -.-> INF
```

| Stage | Runtime | Artifact produced |
|---|---|---|
| 1. Pretraining | Colab T4 | `phase_pretrain_wedge_v1-2/weights/best.pt` (not in this repo) |
| 2. Fine-tuning | Colab T4 | `phase_final_finetune/weights/best.pt` (not in this repo) |
| 3. Export | Colab (CPU export) | `best.tflite` (not in this repo) |
| 4. Inference | Android, Flutter + LiteRT | `Ugritic.apk` (not in this repo) |

The Colab checkpoints and training outputs lived on Google Drive
(`/content/drive/MyDrive/ugaritic_ocr3/`) and are not part of this snapshot.
Only the exported `best.tflite` survives, and it is excluded from Git by
project decision (see [MODEL_CARD.md](MODEL_CARD.md)).

## 2. Notebook map — `Code/Untitled0.ipynb`

The notebook has **64 cells** and was executed on a Colab **T4 GPU**
(Python 3.13.15, torch 2.11.0+cu128, Ultralytics 8.4.146). It is preserved
exactly as executed, including failed and abandoned cells.

### 2.1 Cells 0–14 — abandoned Hangul experiment

Cells 0–13 are an unrelated experiment on a Korean Hangul dataset
(`/content/hangul_dataset/yolo_dataset_v2`, YOLO11n, 21,487 train images).
The cell that failed there ("`ultralytics` not installed") was abandoned.
Cell 14 is the single marker `#final` that starts the Ugaritic work.

### 2.2 Ugaritic pipeline (cells 15–63)

| Cell(s) | Purpose | Output state |
|---|---|---|
| 15–18 | Environment and Drive checks; locate pretraining checkpoint | Cell 18 prints `phase_pretrain_wedge_v1-2` and **10** logged epochs; `best.pt` exists = True |
| 19 | Pair `images/` ↔ `label/`, split with seed 7, write `real_finetune.yaml` | **80 pairs → 68 train / 12 val**; class list `U10380…U1039D` |
| 20 | **Recorded fine-tune** (50 epochs) from the pretrain checkpoint | Final validation: P 0.697 · R 0.378 · mAP50 0.412 · mAP50-95 0.241; 50 epochs in 0.113 h |
| 21–24 | Dataset statistics with `REAL_LABELED_DIR` | **Failed** — `NameError: REAL_LABELED_DIR is not defined`; cell 24 fails on missing `ultralytics` |
| 25–30 | Copy-paste augmentation: crop signs, inverse-frequency sampling, compose 180 images, merge into `train_merged` | No saved output |
| 32 | Second fine-tune on merged data (`batch=8`, `name="phase_final_finetune"`) | **No saved output** — cannot be confirmed as executed |
| 35–39 | Post-processing: constants, `cluster_lines`, `detect_signs`, `draw_predictions` | No saved output |
| 40–41 | Install `jiwer`, `gradio`; launch Gradio demo | Share link issued (temporary, dead) |
| 42–49 | Neo-Assyrian label generation from CDLI SAA segment CSV files | 286 labels found; Drive write failures; cell 48 writes **109** label files locally and copies them to Drive; cell 49 zips them (0.1 MB, 103,830 bytes) and triggers a Colab download |
| 50 | Export `best.pt` → TFLite/LiteRT | Success in 29.9 s; saved at `.../weights/best.tflite` |
| 52–53 | Pseudo-label 26 images in `/content/nn` | 151 boxes, 6 images with no detections (folder absent from snapshot) |
| 56 | External test setup | No saved output |
| 57–58 | External evaluation (identical duplicated cells) | TP 195 · FP 452 · FN 521 · P 0.3014 · R 0.2723 · F1 0.2861 · CER 0.8598 · WER 1.1152 over 15 images |
| 59 | Test image sizes | Prints `(1000, 750)` for all samples — differs from snapshot images of the same stem (possible re-export/leakage; see README) |
| 60 | Visualise one sample | **Failed** — `NameError: draw_predictions is not defined` |
| 62 | Resolution spot check | **Failed** — `TypeError: replace() takes at least 2 positional arguments (1 given)` |
| 63 | Detection at `imgsz=1280` with `last.pt` | 72 detections on the sample; output image saved |

### 2.3 Recorded training configuration (cell 20)

```python
PRETRAIN_CKPT = ".../runs_local/phase_pretrain_wedge_v1-2/weights/best.pt"
finetune_model = YOLO(PRETRAIN_CKPT)
finetune_model.train(
    data=ft_yaml_path, epochs=50, imgsz=640, batch=32, workers=2,
    lr0=0.0003, lrf=0.01, warmup_epochs=3.0, patience=15,
    mosaic=1.0, close_mosaic=8, mixup=0.2, cutmix=0.15,
    hsv_h=0.02, hsv_s=0.6, hsv_v=0.35,
    degrees=8.0, translate=0.08, scale=0.3, shear=2.0, perspective=0.0003,
    fliplr=0.5, flipud=0.0,
    project=".../runs_local", name="phase_final_finetune",
)
```

The data YAML (`real_finetune.yaml`) points at `/content/label/images` and
`/content/label/label`, with 30 class names `U10380` … `U1039D`.

> **Note on `fliplr=0.5`** — horizontal mirroring changes cuneiform sign
> identity. This is recorded as a defect in the README (Known Issues) and
> should be `0.0` in any future run.

### 2.4 Export (cell 50)

```
WARNING ⚠️ format='tflite' is deprecated as of 8.4.83 ... Exporting format='litert' instead
Ultralytics 8.4.146 🚀 Python-3.13.15 torch-2.11.0+cu128
YOLO26m summary (fused): 130 layers, 20,372,582 parameters, 0 gradients, 68.2 GFLOPs
LiteRT: starting export with litert_torch 0.9.4
export success ✅ 29.9s, saved as '.../weights/best.tflite'
Export complete (33.4s)
```

The notebook also shows Ultralytics auto-installing `ai-edge-litert==2.2.0`,
`litert-converter==0.4.0`, `litert-torch==0.9.4` and `torchao==0.18.0`.

## 3. Sign inventory and class mapping

Class index `i` maps to Unicode `U+10380 + i`, to the transliteration below,
and to the class name used in `label/classes.txt` (one glyph per line, in
order). All three — label files, notebook, and app — must agree on this
order.

| # | Glyph | Unicode | Name | Translit | # | Glyph | Unicode | Name | Translit |
|---:|:---:|:---:|---|:---:|---:|:---:|:---:|---|:---:|
| 0 | 𐎀 | `U+10380` | ALPA | `a` | 15 | 𐎏 | `U+1038F` | DHAL | `dh` |
| 1 | 𐎁 | `U+10381` | BETA | `b` | 16 | 𐎐 | `U+10390` | NUN | `n` |
| 2 | 𐎂 | `U+10382` | GAMLA | `g` | 17 | 𐎑 | `U+10391` | ZU | `Z` |
| 3 | 𐎃 | `U+10383` | KHA | `kh` | 18 | 𐎒 | `U+10392` | SAMKA | `s` |
| 4 | 𐎄 | `U+10384` | DELTA | `d` | 19 | 𐎓 | `U+10393` | AIN | `'` |
| 5 | 𐎅 | `U+10385` | HO | `h` | 20 | 𐎔 | `U+10394` | PU | `p` |
| 6 | 𐎆 | `U+10386` | WO | `w` | 21 | 𐎕 | `U+10395` | SADE | `S` |
| 7 | 𐎇 | `U+10387` | ZETA | `z` | 22 | 𐎖 | `U+10396` | QOPA | `q` |
| 8 | 𐎈 | `U+10388` | HOTA | `H` | 23 | 𐎗 | `U+10397` | RASHA | `r` |
| 9 | 𐎉 | `U+10389` | TET | `T` | 24 | 𐎘 | `U+10398` | THANNA | `th` |
| 10 | 𐎊 | `U+1038A` | YOD | `y` | 25 | 𐎙 | `U+10399` | GHAIN | `gh` |
| 11 | 𐎋 | `U+1038B` | KAF | `k` | 26 | 𐎚 | `U+1039A` | TO | `t` |
| 12 | 𐎌 | `U+1038C` | SHIN | `sh` | 27 | 𐎛 | `U+1039B` | I | `i` |
| 13 | 𐎍 | `U+1038D` | LAMDA | `l` | 28 | 𐎜 | `U+1039C` | U | `u` |
| 14 | 𐎎 | `U+1038E` | MEM | `m` | 29 | 𐎝 | `U+1039D` | SSU | `s2` |

The transliteration is an ASCII research convention (`H`, `T`, `S`, `Z`,
`SADE`=`S`, `s2`) rather than a conventional academic transliteration with
diacritics. Class box counts are in [DATASET.md](DATASET.md).

## 4. On-device pipeline (Dart)

The Android app is a Flutter application (`package ugaritic_ocr_app`,
built at `C:/Users/Eng-m/StudioProjects/untitled3/`). The repository does
not contain its Flutter sources — the details below were recovered from the
shipped **debug** APK, whose `kernel_blob.bin` retains Dart kernel strings
for `lib/main.dart` and `lib/ugaritic_pipeline.dart`.

### 4.1 Flow

```mermaid
sequenceDiagram
    participant U as User
    participant M as main.dart
    participant P as ugaritic_pipeline.dart
    participant Y as ultralytics_yolo (LiteRT)

    U->>M: Pick camera / gallery image
    M->>P: normalizeImageForInference(bytes)
    Note over P: Bake EXIF → long edge ≤ 1600 px → JPEG q92
    P-->>M: Normalised bytes
    M->>Y: load model (assets/models/best.tflite, useGpu:false)
    M->>Y: predict(bytes, confidence, iou) — 35 s timeout
    Y-->>M: Raw detections (boxes, class labels, scores)
    M->>P: resolveClassIndex(label, raw)
    Note over P: "ALPA" / "U10380" / "U+10380" / "10380" / "class N" / number
    M->>P: clusterLines(detections, 0.6)
    M->>P: segmentWords(lines, 1.2)
    M->>P: buildOcrText(words)
    P-->>U: Transliteration / Unicode / gloss / coverage
```

### 4.2 Constants (from the APK)

| Constant / behaviour | Value |
|---|---|
| `kUgariticUnicodeBase` | `0x10380` |
| `kMaxInferenceEdge` | `1600` px |
| Re-encode | JPEG quality 92; original bytes returned on failure |
| Inference timeout | 35 s |
| GPU | `useGpu: false` (CPU; avoids GPU-delegate problems on some devices) |
| Detection cap | `numItemsThreshold: 500` |
| Confidence default / slider | 0.25 / 0.05–0.90 |
| IoU default / slider | 0.5 / 0.10–0.90 |
| Line clustering ratio | 0.6 × median box height |
| Word gap ratio | 1.2 × average box width |
| Box colour | `0xFFE53935` (red) |
| Theme seed | `0xFF8B5E34` (clay copper), Material 3 |
| Ugaritic font | `NotoSansUgaritic-Regular.ttf` (53,244 bytes) |

The notebook-side defaults differ: `CONF_THRESHOLD = 0.15`, `IOU_THRESHOLD = 0.5`,
`IMG_SIZE = 640`, `LINE_Y_THRESHOLD_RATIO = 0.6`, `WORD_GAP_RATIO = 1.2`.

### 4.3 Class resolution quirk

`ultralytics_yolo 0.6.14` on Android returns the class label string in
`box.cls` while its Dart wrapper leaves `classIndex` at 0. `resolveClassIndex`
therefore derives the class from the label string first:

- names: `ALPA` … `SSU` (case-insensitive match against the 30-class order);
- code points: `U10380`, `U+10380`, `10380` (`kUgariticUnicodeBase + index`);
- generic: `class 12`, plain integers;
- numeric fields (`classIndex`, `classIdx`, `class_index`, `clsId`,
  `classId`) are only fallbacks.

### 4.4 Text reconstruction

1. **Reading order** — left to right, top to bottom (Ugaritic writes
   left-to-right).
2. **Lines** — boxes sorted by vertical centre and grouped while the gap
   between successive centres stays within `0.6 × median box height`.
3. **Words** — inside a line, a gap greater than `1.2 × average box width`
   starts a new word.
4. **Transliteration** — each sign maps to its translit token; tokens are
   hyphen-joined inside a word and lines are separated by ` / `.
5. **Unicode** — the same tokens rendered as `U+10380 … U+1039D` glyphs.
6. **Gloss** — `glossForTokens` looks up the hyphen-joined transliteration
   in `kUgariticLexicon` (192 entries such as `b-'-l` → “lord; Baal”,
   `sh-m-m` → “sky, heavens”, `m-y-m` → “water”). If missing, it tries
   proclitics (`w` and · `l` to/for · `b` in/with · `k` like/as) and simple
   suffix/stem heuristics, otherwise marks the word `[?]` and counts it
   against the coverage indicator. The UI labels this explicitly as an
   *approximate gloss, not full grammar*.

### 4.5 Output model

OcrTextResult carries:

- `transliteration` — string with ` / ` between lines;
- `unicodeText` — Ugaritic signs;
- `englishTranslation` — per-word gloss output;
- `lines`, `knownWords`, `totalWords`, `coverage`.

## 5. Native libraries inside the APK

| ABI | Libraries | Notes |
|---|---|---|
| `arm64-v8a` | 10 including `libflutter.so` (37.6 MB), `libLiteRt.so`, `libLiteRtClGlAccelerator.so`, `libultralytics.so`, `libdartjni.so` | Only ABI with the Flutter engine |
| `armeabi-v7a` | 7 — no `libflutter.so` | Installs but cannot run Flutter |
| `x86_64` | 8 — no `libflutter.so` | Same limitation |

Assets include `assets/flutter_assets/assets/models/best.tflite` (identical
SHA-256 to `model/best_tflite_archive/best.tflite`), `kernel_blob.bin`
(76,675,344 bytes), the Noto Sans Ugaritic font, and `ultralytics_yolo`
helper assets.

## 6. Reproducibility gaps

- Colab-local folders (`/content/gg`, `/content/cg`, `/content/nn`) and
  Google Drive checkpoints are not in the repository.
- `real_finetune.yaml` is generated in cell 19, not stored.
- Cell 32 has no output; cells 21–24, 43–47, 60 and 62 failed.
- External test images were `1000 × 750` in the notebook but the same-named
  images in `images/` are larger, so the test set cannot be reconstructed
  exactly (see README).
- The Flutter project sources are not present; `lib/main.dart` and
  `lib/ugaritic_pipeline.dart` are documented from APK inspection.
