"""Run every module once. Used by the dashboard and the PDF report."""
from integration.aggregate import aggregate
from modules.copy_move import detect_copy_move, draw_result
from modules.edges import detect_edges
from modules.ela import perform_ela
from modules.ocr import extract_text
from modules.text_filter import split_matches
from modules.wavelets import haar_decompose, to_display
from preprocessing.image_loader import load_image


def analyze(image_path, reference=None, questioned=None, use_ocr=True):
    """Return (JSON-compatible result, dict of images)."""
    image, info = load_image(image_path)
    ela, ela_stats = perform_ela(image)
    copied = detect_copy_move(image)
    ocr = extract_text(image) if use_ocr else []
    if use_ocr:
        other, text = split_matches(copied["matches"], ocr)
        counts = {"outside_text": len(other), "on_text": len(text)}
    else:
        counts = {"unclassified": len(copied["matches"])}

    signature = None
    if reference and questioned:
        try:
            from modules.signature import compare_signatures   # loads PyTorch
            signature = compare_signatures(reference, questioned)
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
    return result, images
