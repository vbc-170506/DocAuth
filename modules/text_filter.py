"""Separate copy-move matches that lie on printed text."""
import cv2
import numpy as np


def on_text(point, ocr_results, pad=5):
    target = (float(point[0]), float(point[1]))
    return any(
        cv2.pointPolygonTest(np.float32(item["box"]), target, True) >= -pad
        for item in ocr_results)


def split_matches(matches, ocr_results):
    """Return (outside_text, on_text). A match is 'on text' only if both ends are."""
    other, text = [], []
    for a, b in matches:
        both = on_text(a, ocr_results) and on_text(b, ocr_results)
        (text if both else other).append((a, b))
    return other, text
