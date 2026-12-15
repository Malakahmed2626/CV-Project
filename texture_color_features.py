import cv2
import numpy as np

LEVELS = 16
OFFSETS = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]

FEATURE_NAMES = [
    "contrast", "homogeneity", "energy", "correlation", "entropy",
    "R_mean", "R_std", "G_mean", "G_std", "B_mean", "B_std",
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
]


def build_glcm(gray, mask):
    small = (gray // (256 // LEVELS)).astype(int)
    h, w = small.shape
    glcm = np.zeros((LEVELS, LEVELS))

    for dy, dx in OFFSETS:
        y1, y2 = max(0, -dy), h - max(0, dy)
        x1, x2 = max(0, -dx), w - max(0, dx)

        first = small[y1:y2, x1:x2]
        second = small[y1 + dy:y2 + dy, x1 + dx:x2 + dx]
        inside = mask[y1:y2, x1:x2] & mask[y1 + dy:y2 + dy, x1 + dx:x2 + dx]

        np.add.at(glcm, (first[inside], second[inside]), 1)

    glcm = glcm + glcm.T
    return glcm / glcm.sum()


def glcm_features(glcm):
    i, j = np.meshgrid(np.arange(LEVELS), np.arange(LEVELS), indexing="ij")

    contrast = np.sum(glcm * (i - j) ** 2)
    homogeneity = np.sum(glcm / (1 + (i - j) ** 2))
    energy = np.sum(glcm ** 2)

    mean_i = np.sum(i * glcm)
    mean_j = np.sum(j * glcm)
    std_i = np.sqrt(np.sum(glcm * (i - mean_i) ** 2))
    std_j = np.sqrt(np.sum(glcm * (j - mean_j) ** 2))
    correlation = np.sum(glcm * (i - mean_i) * (j - mean_j)) / (std_i * std_j + 1e-12)

    p = glcm[glcm > 0]
    entropy = -np.sum(p * np.log2(p))

    return [contrast, homogeneity, energy, correlation, entropy]


def color_features(image_bgr, mask):
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    values = []
    for image in (rgb, hsv):
        for channel in range(3):
            pixels = image[:, :, channel][mask]
            values.append(pixels.mean())
            values.append(pixels.std())
    return values


def extract_texture_color_features(image_bgr, mask=None):
    if mask is None:
        mask = np.ones(image_bgr.shape[:2], dtype=bool)
    else:
        mask = mask > 0

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    values = glcm_features(build_glcm(gray, mask)) + color_features(image_bgr, mask)
    return dict(zip(FEATURE_NAMES, map(float, values)))


if __name__ == "__main__":
    image = cv2.imread("leaf.jpg")
    features = extract_texture_color_features(image)
    for name, value in features.items():
        print(name, round(value, 4))
