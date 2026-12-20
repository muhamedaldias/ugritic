# Dataset Audit

This document describes the dataset snapshot exactly as it exists in this
repository — without cleaning, renaming or repairing anything. Counts were
computed directly from `images/` and `label/` (SHA-256 hashing, label parsing
and stem matching). Use this audit as the input to any cleanup or retraining
work.

## 1. At a glance

| Item | Count |
|---|---:|
| Images in `images/` | **184** JPEG (`.JPG` 102, `.jpg` 82) |
| Total image size | ≈ 118.9 MiB |
| Distinct image resolutions | 60 |
| Byte-identical duplicate groups | 8 pairs |
| Files in `label/` | **155** (153 `.txt` + 2 `.json`) |
| Valid Ugaritic YOLO label files (classes 0–29) | **138** · 6,161 boxes |
| …paired with an existing image | **127** · 5,747 boxes |
| …with no matching image (orphan) | **11** · 414 boxes |
| Empty `.txt` files | **6** (5 have an image, 1 is orphan) |
| Neo-Assyrian label files (classes > 29) | **6** (all have images) |
| Class-list `.txt` files | **3** (`classes.txt`, `classes (2).txt`, `ugaritic_symbols_classes.txt`) |
| JSON exports (Roboflow-style) | **2** (`0000609230_OG.json`, `Baal_epic_mp3h8964.json`) |
| Images with **no** valid Ugaritic label | **57** (46 no `.txt`, 5 empty `.txt`, 6 Neo-Assyrian `.txt`) |
| Classes present in paired data | **30 / 30** |
| Class imbalance (paired) | **59.3 : 1** — LAMDA 593 vs THANNA 10 |
| Median boxes per paired label file | 25 |
| Largest label file | `P1180250_…_rwk.txt` — 496 boxes |

> **Why 153 labels but 127 pairs?** The project report counts 153 labelled
> images, which equals the number of `.txt` files in `label/`. Only 138 of
> those are valid Ugaritic YOLO labels, and only 127 have a matching image
> in `images/`. The notebook's recorded split used **80** pairs, i.e. the
> snapshot was assembled from more than one export state.

## 2. Label formats

### 2.1 YOLO `.txt`

One box per line, normalised to `[0, 1]`:

```text
<class_id> <x_center> <y_center> <width> <height>
```

- Class ids run `0–29` (Ugaritic, see §3). Any file containing a class id
  above 29 is flagged as Neo-Assyrian and excluded from Ugaritic counts.
- `label/classes.txt` lists the 30 Ugaritic glyphs (one per line, e.g. `𐎀`
  … `𐎝`), matching the Unicode order `U+10380` … `U+1039D`.
- `classes (2).txt` and `ugaritic_symbols_classes.txt` are additional
  class-list copies; their exact contents were not needed for this audit.

### 2.2 JSON exports

Two Roboflow-style files store pixel-space boxes with glyph labels:

```json
[
  {
    "image": "0000609230_OG.JPG",
    "annotations": [
      {
        "label": "𐎍",
        "coordinates": { "x": 0, "y": 0, "width": 0, "height": 0 }
      }
    ]
  }
]
```

| File | Entries | Annotations | Image also has `.txt`? |
|---|---:|---:|---|
| `label/0000609230_OG.json` | 1 | 19 | yes |
| `label/Baal_epic_mp3h8964.json` | 1 | 57 | yes |

They are kept as alternate exports; they are not used by the notebook.

## 3. Class inventory and balance

Class index `i` ↔ Unicode `U+10380 + i` ↔ class name ↔ ASCII transliteration.

- **Paired boxes** — boxes in the 127 valid label files that have an image
  (sum **5,747**).
- **All valid boxes** — boxes across all 138 valid Ugaritic label files,
  including orphans (sum **6,161**).

| # | Glyph | Unicode | Unicode name | Class | Translit | Paired | Share | All valid |
|---:|:---:|:---:|---|---|:---:|---:|---:|---:|
| 0 | 𐎀 | `U+10380` | UGARITIC LETTER ALPA | ALPA | `a` | 289 | 5.0% | 296 |
| 1 | 𐎁 | `U+10381` | UGARITIC LETTER BETA | BETA | `b` | 311 | 5.4% | 327 |
| 2 | 𐎂 | `U+10382` | UGARITIC LETTER GAMLA | GAMLA | `g` | 285 | 5.0% | 310 |
| 3 | 𐎃 | `U+10383` | UGARITIC LETTER KHA | KHA | `kh` | 125 | 2.2% | 138 |
| 4 | 𐎄 | `U+10384` | UGARITIC LETTER DELTA | DELTA | `d` | 171 | 3.0% | 183 |
| 5 | 𐎅 | `U+10385` | UGARITIC LETTER HO | HO | `h` | 171 | 3.0% | 185 |
| 6 | 𐎆 | `U+10386` | UGARITIC LETTER WO | WO | `w` | 58 | 1.0% | 59 |
| 7 | 𐎇 | `U+10387` | UGARITIC LETTER ZETA | ZETA | `z` | 65 | 1.1% | 67 |
| 8 | 𐎈 | `U+10388` | UGARITIC LETTER HOTA | HOTA | `H` | 143 | 2.5% | 159 |
| 9 | 𐎉 | `U+10389` | UGARITIC LETTER TET | TET | `T` | 86 | 1.5% | 90 |
| 10 | 𐎊 | `U+1038A` | UGARITIC LETTER YOD | YOD | `y` | 562 | 9.8% | 655 |
| 11 | 𐎋 | `U+1038B` | UGARITIC LETTER KAF | KAF | `k` | 253 | 4.4% | 265 |
| 12 | 𐎌 | `U+1038C` | UGARITIC LETTER SHIN | SHIN | `sh` | 168 | 2.9% | 172 |
| 13 | 𐎍 | `U+1038D` | UGARITIC LETTER LAMDA | LAMDA | `l` | 593 | 10.3% | 642 |
| 14 | 𐎎 | `U+1038E` | UGARITIC LETTER MEM | MEM | `m` | 216 | 3.8% | 218 |
| 15 | 𐎏 | `U+1038F` | UGARITIC LETTER DHAL | DHAL | `dh` | 25 | 0.4% | 29 |
| 16 | 𐎐 | `U+10390` | UGARITIC LETTER NUN | NUN | `n` | 460 | 8.0% | 487 |
| 17 | 𐎑 | `U+10391` | UGARITIC LETTER ZU | ZU | `Z` | 13 | 0.2% | 13 |
| 18 | 𐎒 | `U+10392` | UGARITIC LETTER SAMKA | SAMKA | `s` | 39 | 0.7% | 40 |
| 19 | 𐎓 | `U+10393` | UGARITIC LETTER AIN | AIN | `'` | 127 | 2.2% | 129 |
| 20 | 𐎔 | `U+10394` | UGARITIC LETTER PU | PU | `p` | 136 | 2.4% | 139 |
| 21 | 𐎕 | `U+10395` | UGARITIC LETTER SADE | SADE | `S` | 222 | 3.9% | 242 |
| 22 | 𐎖 | `U+10396` | UGARITIC LETTER QOPA | QOPA | `q` | 174 | 3.0% | 182 |
| 23 | 𐎗 | `U+10397` | UGARITIC LETTER RASHA | RASHA | `r` | 370 | 6.4% | 413 |
| 24 | 𐎘 | `U+10398` | UGARITIC LETTER THANNA | THANNA | `th` | 10 | 0.2% | 10 |
| 25 | 𐎙 | `U+10399` | UGARITIC LETTER GHAIN | GHAIN | `gh` | 20 | 0.3% | 20 |
| 26 | 𐎚 | `U+1039A` | UGARITIC LETTER TO | TO | `t` | 527 | 9.2% | 563 |
| 27 | 𐎛 | `U+1039B` | UGARITIC LETTER I | I | `i` | 89 | 1.5% | 89 |
| 28 | 𐎜 | `U+1039C` | UGARITIC LETTER U | U | `u` | 28 | 0.5% | 28 |
| 29 | 𐎝 | `U+1039D` | UGARITIC LETTER SSU | SSU | `s2` | 11 | 0.2% | 11 |
| | | | | | **Total** | **5,747** | **100%** | **6,161** |

![Paired sign instances by class](assets/class-distribution.svg)

**Rare classes (< 30 paired boxes):** THANNA 10 · SSU 11 · ZU 13 · GHAIN 20 ·
DHAL 25 · U 28. These six classes cannot be learned reliably from the
paired subset alone — the notebook's inverse-frequency sampling and
copy-paste composites were aimed at this problem.

## 4. File-level audit

### 4.1 Images without a valid Ugaritic label (57)

- **46 images** have no `.txt` label at all.
- **5 images** have an empty `.txt` label:
  `0000404983_OG`, `0000404984_OG`, `0000513994_OG`, `0000609403_OG`,
  `0000975821_OG`.
- **6 images** have Neo-Assyrian labels (class ids > 29):
  `P314346_train_80`, `P334311_train_72`, `P336655_train_38`,
  `P336655_train_39`, `P336670_train_24`, `P404881_train_7`.

### 4.2 Orphan labels — valid Ugaritic `.txt` with no matching image (11)

| Label file | Boxes |
|---|---:|
| `0000215269_OG (1).txt` | 129 |
| `0000217399_OG (2).txt` | 13 |
| `0000221011_OG (1).txt` | 32 |
| `0000404944_OG.txt` | 20 |
| `0000404945_OG.txt` | 10 |
| `0000404952_OG.txt` | 64 |
| `0000404953_OG.txt` | 13 |
| `0000404979_OG.txt` | 43 |
| `0000864572_OG (1).txt` | 79 |
| `0001345123_OG (2).txt` | 10 |
| `0001345204_OG (2).txt` | 1 |
| **Total** | **414** |

There is also one orphan **empty** label: `0001345173_OG (2).txt` (no image).

### 4.3 Empty `.txt` files (6)

`0000404983_OG.txt`, `0000404984_OG.txt`, `0000513994_OG.txt`,
`0000609403_OG.txt`, `0000975821_OG.txt`, and the orphan
`0001345173_OG (2).txt`.

### 4.4 Neo-Assyrian label files mixed into `label/` (6)

These use a different label space (single model classes from the Assyrian
pretraining set, up to class 276–277) and **must not** be read as Ugaritic:

| File | Boxes | Class id range |
|---|---:|---|
| `P314346_train_80.txt` | 78 | 8–276 |
| `P334311_train_72.txt` | 200 | 1–276 |
| `P336655_train_38.txt` | 56 | 1–276 |
| `P336655_train_39.txt` | 76 | 1–267 |
| `P336670_train_24.txt` | 36 | 7–261 |
| `P404881_train_7.txt` | 104 | 1–277 |

Their matching images (`P314346_train_80.jpg`, `P334311_train_72.jpg`,
`P336655_train_38.jpg`, `P336655_train_39.jpg`, `P336670_train_24.jpg`,
`P404881_train_7.jpg`) exist in `images/` and are small crops (402–944 px
per side), consistent with the segment-level Neo-Assyrian pretraining data.

### 4.5 Class-list files (3)

`label/classes.txt` (30 Ugaritic glyphs), `label/classes (2).txt`,
`label/ugaritic_symbols_classes.txt`. They are not YOLO label files and must
be skipped by any stem-matching loader.

### 4.6 Byte-identical duplicate images (8 pairs)

Verified by SHA-256:

| Original | Duplicate copy |
|---|---|
| `0000217399_OG.JPG` | `0000217399_OG - Copy.JPG` |
| `0000404934_OG.JPG` | `0000404934_OG (1).JPG` |
| `0000404976_OG.JPG` | `0000404976_OG - Copy.JPG` |
| `0000404985_OG.JPG` | `0000404985_OG (1).JPG` |
| `5k9v10.jpg` | `5k9v10 (1).jpg` |
| `Baal_epic_mp3h8951.jpg` | `Baal_epic_mp3h8951 (1).jpg` |
| `Baal_epic_mp3h8952.jpg` | `Baal_epic_mp3h8952 (1).jpg` |
| `P1180250_Louvre_Langue_ougaritique_Tablette_poeme_mythologique_AO16641_et_16642_rwk.jpg` | `…_rwk (1).jpg` |

Duplicates inflate image count and can leak between train and validation
splits if both copies end up in different subsets.

### 4.7 Heaviest label files (paired)

| Label file | Boxes |
|---|---:|
| `P1180250_Louvre_…_rwk.txt` | 496 |
| `0000215270_OG.txt` | 254 |
| `0000215265_OG.txt` | 162 |
| `Baal_epic_mp3h8942.txt` | 153 |
| `0000215271_OG.txt` | 151 |
| `0000215269_OG.txt` | 148 |

These dense tablets define the hard end of the task; see the per-image CER
chart in the README (`P1180250` CER 0.703, 55 TP / 441 FN).

## 5. How the notebook used the data

- **Cell 19** — intersected image and label stems, shuffled with seed `7`,
  held out `max(2, round(0.15 × n))` images for validation, and copied
  pairs into `/content/label/…`. At that moment **80 pairs** existed and
  produced **68 train / 12 val** (`real_finetune.yaml`).
- **Cells 25–30** — copy-paste augmentation: cropped signs with
  `CROP_PAD = 4`, sampled classes with inverse-frequency weights, composed
  **180** synthetic images (4–10 signs each, scale 0.8–1.3, random
  horizontal flip, non-overlapping placement), merged them into
  `train_merged` and wrote `real_finetune.yaml` for the second run.
- The recorded run (cell 20) trained and validated on the **original 12-image
  validation split**, giving 454 validation instances.

The snapshot (127 pairs) is larger than the 80 pairs used by the notebook,
so re-running the notebook today would produce a slightly different split
and would need the split code to be reviewed (grouping duplicates, sorting
deterministically).

## 6. Cleanup checklist (before any retraining)

- [ ] Remove the 6 Neo-Assyrian `.txt` files (and decide whether their
      images belong here at all).
- [ ] Remove the 3 class-list `.txt` files from `label/`.
- [ ] Remove or resolve the 6 empty `.txt` files.
- [ ] Match the 11 orphan Ugaritic labels to images or archive them.
- [ ] Deduplicate the 8 identical image pairs before splitting.
- [ ] Decide which of the 46 unlabelled images are usable and label them;
      otherwise exclude them.
- [ ] Build an explicit manifest (image, label, split, source, license) and
      split **by tablet**, preventing same-tablet images from crossing
      train/val/test.
- [ ] Address the 59 : 1 class imbalance with per-class metrics reported.
- [ ] Record provenance and licensing for every photograph; they are not
      documented in this snapshot.
