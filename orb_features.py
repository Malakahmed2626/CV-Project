import cv2
import numpy as np


def preprocess_leaf_image(image_path_or_bgr, target_size=(256, 256)):
    if isinstance(image_path_or_bgr, np.ndarray):
        image = image_path_or_bgr.copy()
    else:
        image = cv2.imread(str(image_path_or_bgr))

    if image is None:
        return None, None, None

    h, w = image.shape[:2]
    size = max(h, w)
    top, left = (size - h) // 2, (size - w) // 2
    image = cv2.copyMakeBorder(
        image,
        top,
        size - h - top,
        left,
        size - w - left,
        cv2.BORDER_REPLICATE,
    )
    image = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    border_pixels = np.concatenate([
        blur[0, :], blur[-1, :], blur[:, 0], blur[:, -1]
    ])
    is_clean_bg = np.std(border_pixels) < 30 and np.mean(border_pixels) > 150

    if is_clean_bg:
        _, mask = cv2.threshold(
            blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        gc_mask = np.zeros(target_size, np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        margin = int(target_size[0] * 0.12)
        rect = (margin, margin, target_size[0] - 2 * margin, target_size[1] - 2 * margin)
        cv2.grabCut(image, gc_mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
        mask = np.where((gc_mask == 2) | (gc_mask == 0), 0, 255).astype("uint8")

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if num_labels > 1:
        img_center = np.array([target_size[0] / 2.0, target_size[1] / 2.0])
        best_label = 1
        best_score = -1.0
        for label_id in range(1, num_labels):
            area = stats[label_id, cv2.CC_STAT_AREA]
            if area < 300:
                continue
            dist = np.linalg.norm(centroids[label_id] - img_center)
            score = area / (1.0 + 0.02 * dist)
            if score > best_score:
                best_score = score
                best_label = label_id

        clean_mask = np.zeros_like(mask)
        clean_mask[labels == best_label] = 255
        mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return rgb, gray, mask


def _create_orb(nfeatures=200):
    return cv2.ORB_create(nfeatures=nfeatures)


def get_orb_keypoints_and_descriptors(gray, mask, nfeatures=200):
    orb = _create_orb(nfeatures=nfeatures)
    keypoints, descriptors = orb.detectAndCompute(gray, mask)
    return keypoints, descriptors


def get_orb_image(gray, mask, nfeatures=200):
    keypoints, _ = get_orb_keypoints_and_descriptors(gray, mask, nfeatures=nfeatures)
    img_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    out = cv2.drawKeypoints(
        img_bgr,
        keypoints,
        None,
        color=(0, 255, 0),
        flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT,
    )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def extract_orb_features(gray, mask, nfeatures=200):
    keypoints, descriptors = get_orb_keypoints_and_descriptors(
        gray, mask, nfeatures=nfeatures
    )

    features = {}
    num_kp = len(keypoints) if keypoints is not None else 0
    features["orb_num_keypoints"] = float(num_kp)

    if num_kp > 0:
        responses = np.array([kp.response for kp in keypoints], dtype=np.float32)
        sizes = np.array([kp.size for kp in keypoints], dtype=np.float32)
        features["orb_response_mean"] = float(np.mean(responses))
        features["orb_response_std"] = float(np.std(responses))
        features["orb_size_mean"] = float(np.mean(sizes))
        features["orb_size_std"] = float(np.std(sizes))
    else:
        features["orb_response_mean"] = 0.0
        features["orb_response_std"] = 0.0
        features["orb_size_mean"] = 0.0
        features["orb_size_std"] = 0.0

    if descriptors is not None and len(descriptors) > 0:
        desc_mean = np.mean(descriptors, axis=0)
        desc_std = np.std(descriptors, axis=0)
    else:
        desc_mean = np.zeros(32, dtype=np.float32)
        desc_std = np.zeros(32, dtype=np.float32)

    for i in range(32):
        features[f"orb_desc_mean_{i}"] = float(desc_mean[i])
        features[f"orb_desc_std_{i}"] = float(desc_std[i])

    return features