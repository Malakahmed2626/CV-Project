import cv2

size = 256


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
