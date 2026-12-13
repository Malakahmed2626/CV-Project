# 🌿 Plant Leaf Dataset — Merging & Preprocessing (EgyPLI + ImageCLEF 2011)

This repo contains the **dataset preparation and preprocessing** part of a plant leaf recognition project. It merges two leaf image datasets into one clean dataset and provides the preprocessing function used by the later stages (segmentation, feature extraction, training, app).

## Datasets

The images are **not included** in this repo. Download them from the original sources:

| Dataset | Description | Link |
|---|---|---|
| EgyPLI | Egyptian plant leaf images, one folder per class | [Kaggle](https://www.kaggle.com/datasets/mahmoudshaheen1134/plant-leaf-image-dataset) |
| ImageCLEF 2011 | Mediterranean tree leaves, each image with an XML metadata file | [ImageCLEF 2011 Plants](https://www.imageclef.org/2011/plants) |

## Result

The final merged dataset has **52 classes and 6,233 images** (3,588 from EgyPLI, 2,645 from ImageCLEF).

Cleaning steps (`dataset.py`):
- Unified species names across both datasets (Fig → *Ficus carica*, Persimmon → *Diospyros kaki*)
- Removed ImageCLEF test images without labels
- Removed foliage (multi-leaf) and dead leaf images
- Removed broken and duplicate images
- Kept only classes with at least 30 images

Preprocessing (`preprocessing.py`, applied on the fly to each image):
- Resize to 256×256 while keeping the leaf shape (white padding, no stretching)
- Convert to RGB, Grayscale and HSV
- Blur the grayscale image: Gaussian for scans and pseudoscans, Median for photographs

> ⚠️ The dataset is imbalanced: EgyPLI classes have 159–600 images, while most ImageCLEF classes have 30–140.

## Files

```
├── dataset.py         # merge datasets, unify names, choose classes, organize folders
├── preprocessing.py   # preprocess_for_pipeline(): resize, RGB, grayscale, HSV, blur
├── label_map.csv      # unified class names (filled by hand)
├── metadata.csv       # image paths, labels, source, acquisition type
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

Put the downloaded datasets in this structure:

```
data/
├── EgyPLI/        # class folders directly inside
└── ImageCLEF/     # images + XML files (subfolders are fine)
```

## How to Run

**1. Scan the datasets** — in `dataset.py` set `step = "scan"`, then:
```bash
python dataset.py
```
This creates `metadata_raw.csv`. The included `label_map.csv` already has the unified names and is not overwritten.

**2. Build the merged dataset** — set `step = "build"`, then:
```bash
python dataset.py
```
Output: `data_organized/` (one folder per class) and `metadata.csv`.

**3. Use the preprocessing in later stages:**
```python
from preprocessing import preprocess_for_pipeline

result = preprocess_for_pipeline(image_path, acquisition_type)
result["gray"], result["hsv"], result["rgb"], result["bgr"]
```
