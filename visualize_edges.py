from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt
from edge_features import get_edge_images

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "dataset"
OUT_DIR = ROOT / "preview_images"
OUT_DIR.mkdir(exist_ok=True)


def preprocess_image(image_path):
    image = cv2.imread(str(image_path))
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
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), gray, mask


all_images = [p for p in BASE_DIR.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
samples = random.sample(all_images, min(5, len(all_images)))

for idx, img_path in enumerate(samples, 1):
    rgb, gray, mask = preprocess_image(img_path)
    edge_imgs = get_edge_images(gray, mask)

    fig, axes = plt.subplots(1, 5, figsize=(15, 3))
    titles = ["Original", "Mask", "Sobel", "Canny", "Veins"]
    imgs = [rgb, mask, edge_imgs["sobel"], edge_imgs["canny"], edge_imgs["veins"]]

    for ax, title, im in zip(axes, titles, imgs):
        ax.imshow(im, cmap=None if title == "Original" else "gray")
        ax.set_title(title)
        ax.axis("off")

    plt.suptitle(f"{img_path.parent.name} - {img_path.name}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"sample_{idx}_{img_path.parent.name}.png", dpi=150)
    plt.close()

print(f"Saved preview images to: {OUT_DIR}")