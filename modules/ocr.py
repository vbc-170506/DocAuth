"""Text extraction with EasyOCR."""
from functools import lru_cache

import numpy as np
from PIL import ImageDraw


@lru_cache(maxsize=2)
def get_reader(languages=("en",), gpu=False):
    import easyocr                       # slow import, so only when needed
    return easyocr.Reader(list(languages), gpu=gpu, verbose=False)


def extract_text(image, reader=None):
    """Return [{'text', 'confidence', 'box': [[x, y] x4]}]."""
    reader = reader or get_reader()
    bgr = np.array(image.convert("RGB"))[:, :, ::-1].copy()
    return [
        {
            "text": text,
            "confidence": round(float(conf), 3),
            "box": [[int(x), int(y)] for x, y in box],
        }
        for box, text, conf in reader.readtext(bgr)
    ]


def draw_boxes(image, results, min_confidence=0.5):
    """Green = confident reading, red = low confidence."""
    out = image.convert("RGB")
    draw = ImageDraw.Draw(out)
    for item in results:
        colour = "green" if item["confidence"] >= min_confidence else "red"
        points = [tuple(p) for p in item["box"]]
        draw.line(points + points[:1], fill=colour, width=2)
    return out
