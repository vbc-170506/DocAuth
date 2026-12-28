"""Error Level Analysis (ELA)."""
from io import BytesIO

import numpy as np
from PIL import Image

from config.settings import ELA_QUALITY, ELA_SCALE


def perform_ela(image, quality=ELA_QUALITY, scale=ELA_SCALE):
    """Return (ELA PIL image, statistics dict) for a PIL image."""
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")
    if scale <= 0:
        raise ValueError("scale must be positive")

    original = image.convert("RGB")
    buffer = BytesIO()                       # recompress in memory
    original.save(buffer, "JPEG", quality=int(quality))
    buffer.seek(0)
    recompressed = Image.open(buffer).convert("RGB")

    # int16 avoids uint8 wrap-around when subtracting
    diff = np.abs(np.asarray(original, np.int16) - np.asarray(recompressed, np.int16))
    stats = {                                # measured BEFORE amplification
        "mean_difference": float(diff.mean()),
        "p95_difference": float(np.percentile(diff, 95)),
        "max_difference": int(diff.max()),
    }
    amplified = np.clip(diff * float(scale), 0, 255).astype(np.uint8)
    return Image.fromarray(amplified), stats
