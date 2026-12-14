 import cv2
import numpy as np
DIRECTIONS = {(1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3, (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7}


def _largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError('No leaf found in mask')
    return max(contours, key=cv2.contourArea)


def get_chain_code(mask):
    points = _largest_contour(mask)[:, 0, :]
    steps = np.roll(points, -1, axis=0) - points
    return [DIRECTIONS[int(dx), int(dy)] for dx, dy in steps if (dx, dy) != (0, 0)]


def direction_histogram(chain_code):
    hist = np.bincount(np.array(chain_code, dtype=int), minlength=8).astype(float)
    total = hist.sum()
    return hist / total if total > 0 else hist


def _inner_mask(mask, iterations):
    kernel = np.ones((3, 3), np.uint8)
    return cv2.erode(mask, kernel, iterations=iterations, borderType=cv2.BORDER_CONSTANT, borderValue=0)


def sobel_edges(gray):
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def canny_edges(gray, low=30, high=90):
    return cv2.Canny(gray, low, high)


def _prepare_mask(gray, mask):
    if gray.ndim != 2:
        raise ValueError('Input image must be grayscale')
    if gray.shape != mask.shape:
        raise ValueError('Image and mask dimensions must match')
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def extract_edge_features(gray, mask, erosion_iterations=5):
    mask = _prepare_mask(gray, mask)
    features = {}
    for i, value in enumerate(direction_histogram(get_chain_code(mask))):
        features[f'chain_dir_{i}'] = float(value)
    inner = _inner_mask(mask, erosion_iterations) > 0
    inner_area = max(int(inner.sum()), 1)
    magnitude = sobel_edges(gray)
    values = magnitude[inner] if inner.any() else np.zeros(1)
    features['sobel_mean'] = float(values.mean())
    features['sobel_std'] = float(values.std())
    edges = canny_edges(gray) > 0
    outer = cv2.dilate(mask, np.ones((3, 3), np.uint8)) > 0
    features['canny_density'] = float((edges & outer).sum() / max(int((mask > 0).sum()), 1))
    features['vein_density'] = float((edges & inner).sum() / inner_area)
    return features


def get_edge_images(gray, mask, erosion_iterations=5):
    mask = _prepare_mask(gray, mask)
    inner = _inner_mask(mask, erosion_iterations)
    sobel = cv2.convertScaleAbs(sobel_edges(gray))
    canny = canny_edges(gray)
    veins = cv2.bitwise_and(canny, canny, mask=inner)
    return {'sobel': sobel, 'canny': canny, 'veins': veins}


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 2:
        sys.exit('Usage: python edge_features.py <image>')
    image = cv2.imread(sys.argv[1])
    if image is None:
        sys.exit('Could not read image')
    h, w = image.shape[:2]
    size = max(h, w)
    top, left = ((size - h) // 2, (size - w) // 2)
    image = cv2.copyMakeBorder(image, top, size - h - top, left, size - w - left, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    image = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    for name, value in extract_edge_features(gray, mask).items():
        print(f'{name:15s} {value:.4f}')
    for name, img in get_edge_images(gray, mask).items():
        cv2.imwrite(f'{name}.png', img)
