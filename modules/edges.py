"""Canny edge detection."""
import cv2
import numpy as np


def detect_edges(image, low=50, high=150, blur=5):
    """PIL image -> 2D uint8 edge map (255 = edge)."""
    if not 0 <= low < high:
        raise ValueError("need 0 <= low < high")
    if blur < 1 or blur % 2 == 0:
        raise ValueError("blur must be a positive odd number")
    gray = np.array(image.convert("L"))
    smooth = cv2.GaussianBlur(gray, (blur, blur), 0)
    return cv2.Canny(smooth, low, high)
