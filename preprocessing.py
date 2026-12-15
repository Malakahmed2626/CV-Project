import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

size = 256


def default_metadata():
    local = Path("metadata.csv")
    bundled = Path(__file__).resolve().with_name("metadata.csv")
    if local.is_file() or not bundled.is_file():
        return local
    return bundled


def read_image(path):
    try:
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
    except (OSError, cv2.error) as error:
        raise ValueError(f"Cannot read image: {path}") from error
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def resize_image(img):
    height, width = img.shape[:2]
    scale = size / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_width, new_height), interpolation=interpolation)
    top = (size - new_height) // 2
    left = (size - new_width) // 2
    return cv2.copyMakeBorder(
        resized, top, size - new_height - top, left, size - new_width - left,
        cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


def preprocess_for_pipeline(path, acquisition_type=None):
    bgr = resize_image(read_image(path))
    original_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {
        "bgr": bgr,
        "rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        "gray": cv2.GaussianBlur(original_gray, (5, 5), 0),
        "hsv": cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),
        "original_gray": original_gray,
    }


def iter_preprocessed(metadata_path=None, split=None):
    metadata_path = default_metadata() if metadata_path is None else Path(metadata_path)
    with metadata_path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"image_path", "label"}.issubset(rows.fieldnames or []):
            raise ValueError("metadata.csv requires image_path and label")
        for row in rows:
            if split is not None and row.get("split", "unassigned") != split:
                continue
            path = metadata_path.parent / row["image_path"]
            yield row, preprocess_for_pipeline(path, row.get("acquisition_type"))


def process_dataset(metadata_path=None, save_dir=None):
    target = Path(save_dir) if save_dir is not None else None
    if target is not None:
        if target.exists():
            raise FileExistsError(f"Choose a new --save-dir. Already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=target.parent if target else None) as temp:
        cache = Path(temp) / "cache"
        index = []
        count = 0
        for count, (row, images) in enumerate(iter_preprocessed(metadata_path), 1):
            for key, array in images.items():
                shape = (size, size) if key in ("gray", "original_gray") else (size, size, 3)
                if array.shape != shape or array.dtype != np.uint8:
                    raise ValueError(f"Invalid {key} for {row['image_path']}")
            if target is not None:
                folder = Path(row["image_path"]).parent.name or "images"
                if folder in (".", ".."):
                    raise ValueError("Invalid class folder")
                relative = Path(folder) / f"{count:06d}.npz"
                (cache / folder).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache / relative, **images)
                index.append({**row, "npz_path": relative.as_posix()})
            if count % 1000 == 0:
                print(f"Processed {count} images")
        if not count:
            raise ValueError("No images found in metadata")
        if target is not None:
            with (cache / "index.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=index[0].keys())
                writer.writeheader()
                writer.writerows(index)
            cache.rename(target)
    print(f"Checked {count} images at {size}x{size}, uint8")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", help="CSV path, defaults to the project's metadata.csv")
    parser.add_argument("--save-dir", help="Optional new folder for .npz files and index.csv")
    args = parser.parse_args()
    process_dataset(args.metadata, args.save_dir)
