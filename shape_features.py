
import cv2
import numpy as np


# 1. Extract the largest external contour
def extract_contour(mask):

    if mask is None:
        raise ValueError("Mask is empty")

    if len(mask.shape) != 2:
        raise ValueError("Mask must be a grayscale binary image")

    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError("No contours found in mask")

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) == 0:
        raise ValueError("Invalid contour")

    return contour


# 2. Calculate Area
def calculate_area(contour):

    return cv2.contourArea(contour)


# 3. Calculate Perimeter
def calculate_perimeter(contour):

    return cv2.arcLength(contour, True)


# 4. Calculate Aspect Ratio
def calculate_aspect_ratio(contour):

    x, y, w, h = cv2.boundingRect(contour)

    if h == 0:
        return 0.0

    return w / h


# 5. Calculate Circularity
def calculate_circularity(area, perimeter):

    if perimeter == 0:
        return 0.0

    return (4 * np.pi * area) / (perimeter ** 2)


# 6. Calculate Solidity
def calculate_solidity(contour, area):

    hull = cv2.convexHull(contour)

    hull_area = cv2.contourArea(hull)

    if hull_area == 0:
        return 0.0

    return area / hull_area


# 7. Extract all Shape Features
def extract_shape_features(mask):

    contour = extract_contour(mask)

    area = calculate_area(contour)

    perimeter = calculate_perimeter(contour)

    aspect_ratio = calculate_aspect_ratio(contour)

    circularity = calculate_circularity(area, perimeter)

    solidity = calculate_solidity(contour, area)

    return {
        "area": area,
        "perimeter": perimeter,
        "aspect_ratio": aspect_ratio,
        "circularity": circularity,
        "solidity": solidity
    }
