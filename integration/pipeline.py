"""Run every module once. Used by the dashboard and the PDF report."""
import tempfile
from pathlib import Path

from integration.aggregate import aggregate
from modules.copy_move import detect_copy_move, draw_result
from modules.edges import detect_edges
from modules.ela import perform_ela
from modules.ocr import extract_text
from modules.signature_crop import find_signature
from modules.text_filter import split_matches
from modules.wavelets import haar_decompose, to_display
from preprocessing.image_loader import load_image


def analyze(image_path, reference=None, use_ocr=True):
    """Return (JSON-compatible result, dict of images)."""
    image, info = load_image(image_path)
    ela, ela_stats = perform_ela(image)
    copied = detect_copy_move(image)
    ocr = extract_text(image) if use_ocr else []
    if use_ocr:
        other, text = split_matches(copied["matches"], ocr)
        moved = set(copied["moved"])       # rotated/resized text is not normal printing
        other += [m for m in text if m in moved]
        text = [m for m in text if m not in moved]
        counts = {"outside_text": len(other), "on_text": len(text)}
    else:
        counts = {"unclassified": len(copied["matches"])}

    signature, crop = None, find_signature(image, ocr)
    if reference:
        if crop is None:
            signature = {"error": "No 'Signature' label found on the document (OCR must be on)."}
        else:
            try:
                from modules.signature import compare_signatures   # loads PyTorch
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / "questioned.png"
                    crop.save(path)
                    signature = compare_signatures(reference, path)
            except (FileNotFoundError, ValueError) as exc:
                signature = {"error": str(exc)}

    result = {
        "input": info,
        "ela": ela_stats,
        "ocr": ocr,
        "copy_move": {**counts, "regions": [list(map(int, b)) for b in copied["boxes"]]},
        "signature": signature,
        **aggregate(counts, signature),
    }
    images = {"original": image, "ela": ela, "edges": detect_edges(image),
              "copy_move": draw_result(image, copied)}
    for name, band in haar_decompose(image).items():
        images[f"wavelet_{name}"] = to_display(band, name)
    if crop is not None:
        images["signature_crop"] = crop
    return result, images
