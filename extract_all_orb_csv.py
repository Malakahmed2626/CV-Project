from pathlib import Path
import pandas as pd
from orb_features import preprocess_leaf_image, extract_orb_features

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "dataset"
OUTPUT_CSV = ROOT / "orb_features_output.csv"

rows = []
valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}

all_images = [p for p in sorted(BASE_DIR.rglob("*")) if p.suffix.lower() in valid_exts]
total = len(all_images)
print(f"Starting ORB extraction for {total} images...")

for idx, img_path in enumerate(all_images, 1):
    try:
        _, gray, mask = preprocess_leaf_image(img_path)
        if gray is None:
            continue
        feats = extract_orb_features(gray, mask, nfeatures=200)
        feats["image_name"] = img_path.name
        feats["class"] = img_path.parent.name
        rows.append(feats)
        if idx % 500 == 0 or idx == total:
            print(f"Processed {idx}/{total} images...")
    except Exception as e:
        print(f"Error on {img_path}: {e}")

df = pd.DataFrame(rows)
cols = ["image_name", "class"] + [c for c in df.columns if c not in ("image_name", "class")]
df = df[cols]
df.to_csv(OUTPUT_CSV, index=False)
print(f"Done! Extracted {len(df)} images across {df['class'].nunique()} classes.")
print(f"Saved to: {OUTPUT_CSV}")