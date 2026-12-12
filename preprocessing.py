import os
import cv2
import numpy as np
import pandas as pd

size = 256
output_path = "processed"


def resize_image(img):
    h, w = img.shape[:2]
    scale = size / max(h, w)
    img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]
    top = (size - h) // 2
    left = (size - w) // 2
    img = cv2.copyMakeBorder(img, top, size - h - top, left, size - w - left,
                             cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return img


def preprocess_image(path):
    img = cv2.imread(path)
    if img is None:
        print("can't read", path)
        return None

    img = resize_image(img)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    return img, rgb, gray, blur, hsv


def preprocess_for_pipeline(path, acquisition_type):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("can't read " + path)

    img = resize_image(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    if str(acquisition_type).lower() in ("photograph", "natural"):
        gray_blur = cv2.medianBlur(gray, 5)
    else:
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return {"bgr": img, "rgb": rgb, "gray": gray_blur, "hsv": hsv, "original_gray": gray}


if __name__ == "__main__":
    df = pd.read_csv("metadata.csv")
    rgb_paths = []
    gray_paths = []
    hsv_paths = []
    good_rows = []

    for i, row in df.iterrows():
        result = preprocess_image(row["image_path"])
        if result is None:
            continue
        img, rgb, gray, blur, hsv = result

        class_name = row["label"].replace(" ", "_")
        name = os.path.splitext(os.path.basename(row["image_path"]))[0] + ".png"

        rgb_folder = os.path.join(output_path, "rgb", class_name)
        gray_folder = os.path.join(output_path, "gray", class_name)
        hsv_folder = os.path.join(output_path, "hsv", class_name)
        os.makedirs(rgb_folder, exist_ok=True)
        os.makedirs(gray_folder, exist_ok=True)
        os.makedirs(hsv_folder, exist_ok=True)

        cv2.imwrite(os.path.join(rgb_folder, name), img)
        cv2.imwrite(os.path.join(gray_folder, name), blur)
        cv2.imwrite(os.path.join(hsv_folder, name), hsv)

        rgb_paths.append(os.path.join(rgb_folder, name))
        gray_paths.append(os.path.join(gray_folder, name))
        hsv_paths.append(os.path.join(hsv_folder, name))
        good_rows.append(i)

    df = df.loc[good_rows].copy()
    df["rgb_path"] = rgb_paths
    df["gray_path"] = gray_paths
    df["hsv_path"] = hsv_paths
    df.to_csv("processed_metadata.csv", index=False)

    print("processed images:", len(df))
