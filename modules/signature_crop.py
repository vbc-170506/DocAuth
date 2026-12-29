"""Find a signature on a document using its printed label."""
from difflib import SequenceMatcher

from PIL import ImageDraw, ImageStat


def is_signature_label(text):
    """Tolerates OCR slips such as 'Signalure' or 'Slgnature'."""
    return any(
        SequenceMatcher(None, word.strip(".:()"), "signature").ratio() >= 0.75
        for word in text.lower().split())


def find_signature(image, ocr_results):
    """Return the area above a 'Signature' label, or None if there is no label."""
    for item in ocr_results:
        if not is_signature_label(item["text"]):
            continue
        xs, ys = zip(*item["box"])
        left, right, top = max(0, min(xs)), min(image.width, max(xs)), min(ys)
        height = max(ys) - top
        crop_top = max(0, top - 3 * height)
        if top - crop_top < 10:
            continue
        crop = image.crop((left, crop_top, right, top)).convert("RGB")
        paper = tuple(int(v) for v in ImageStat.Stat(crop).median)
        draw, pad = ImageDraw.Draw(crop), height // 4
        for other in ocr_results:            # paint over neighbouring printed text
            ox, oy = zip(*other["box"])
            cx, cy = sum(ox) / len(ox), sum(oy) / len(oy)
            if other is not item and not (left <= cx <= right and crop_top <= cy <= top):
                draw.rectangle([min(ox) - left - pad, min(oy) - crop_top - pad,
                                max(ox) - left + pad, max(oy) - crop_top + pad], fill=paper)
        return crop
    return None
