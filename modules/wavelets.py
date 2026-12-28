"""One-level Haar wavelet decomposition."""
import numpy as np
import pywt


def haar_decompose(image):
    """Return LL, LH, HL, HH float arrays (each about half the image size)."""
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    ll, (lh, hl, hh) = pywt.dwt2(gray, "haar")
    return {"LL": ll, "LH": lh, "HL": hl, "HH": hh}


def to_display(band, name):
    """Scale one component to 0-255 for viewing only."""
    values = band if name == "LL" else np.abs(band)
    low, high = values.min(), values.max()
    if high == low:
        return np.zeros(values.shape, np.uint8)
    return ((values - low) / (high - low) * 255).astype(np.uint8)
