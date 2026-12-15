from pathlib import Path
import cv2
import pandas as pd
from edge_features import extract_edge_features

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "dataset"
OUTPUT_CSV = ROOT / "edge_features_output.csv"


def preprocess_image(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None, None
    h, w = image.shape[:2]
    size = max(h, w)
    top, left = (size - h) // 2, (size - w) // 2
    image = cv2.copyMakeBorder(
        image, top, size - h - top, left, size - w - left,
        cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(
        cv2.GaussianBlur(gray, (5, 5), 0), 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return gray, mask


rows = []
valid_exts = {".jpg", ".jpeg", ".png", ".bmp"}

for img_path in sorted(BASE_DIR.rglob("*")):
    if img_path.suffix.lower() not in valid_exts:
        continue
    try:
        gray, mask = preprocess_image(img_path)
        if gray is None:
            continue
        feats = extract_edge_features(gray, mask)
        feats["image_name"] = img_path.name
        feats["class"] = img_path.parent.name
        rows.append(feats)
    except Exception as e:
        print(f"Skipped {img_path.name}: {e}")

df = pd.DataFrame(rows)
cols = ["image_name", "class"] + [c for c in df.columns if c not in ("image_name", "class")]
df = df[cols]
df.to_csv(OUTPUT_CSV, index=False)

print(f"Done! Extracted {len(df)} images across {df['class'].nunique()} classes.")
print(f"Saved to: {OUTPUT_CSV}")