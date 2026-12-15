from pathlib import Path
import random
import matplotlib.pyplot as plt
from orb_features import (
    preprocess_leaf_image,
    get_orb_image,
    get_orb_keypoints_and_descriptors,
)

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "dataset"
OUT_DIR = ROOT / "orb_preview_images"
OUT_DIR.mkdir(exist_ok=True)

all_images = [p for p in BASE_DIR.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
samples = random.sample(all_images, min(5, len(all_images)))

for idx, img_path in enumerate(samples, 1):
    rgb, gray, mask = preprocess_leaf_image(img_path)
    if gray is None:
        continue
    kps, _ = get_orb_keypoints_and_descriptors(gray, mask, nfeatures=200)
    orb_img = get_orb_image(gray, mask, nfeatures=200)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ["Original", "Smart Mask", f"ORB Keypoints ({len(kps)})"]
    imgs = [rgb, mask, orb_img]

    for ax, title, im in zip(axes, titles, imgs):
        ax.imshow(im, cmap="gray" if title == "Smart Mask" else None)
        ax.set_title(title)
        ax.axis("off")

    plt.suptitle(f"{img_path.parent.name} - {img_path.name}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"orb_sample_{idx}_{img_path.parent.name}.png", dpi=150)
    plt.close()

print(f"Saved ORB preview images to: {OUT_DIR}")