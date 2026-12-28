"""Signature preprocessing, shared by training and inference."""
import cv2
import numpy as np


def preprocess_signature(path, size=224):
    """Return a size x size uint8 image: dark ink on clean white."""
    data = np.fromfile(str(path), np.uint8)          # handles any Windows path
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if gray is None:
        raise ValueError(f"Cannot read image: {path}")
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if not ink.any() or gray.min() == gray.max():
        raise ValueError(f"No signature found: {path}")
    clean = np.where(ink > 0, gray, 255).astype(np.uint8)    # remove paper noise
    x, y, w, h = cv2.boundingRect(ink)
    crop = clean[y:y + h, x:x + w]
    side = max(w, h) + 20
    square = np.full((side, side), 255, np.uint8)            # pad, don't stretch
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = crop
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)
