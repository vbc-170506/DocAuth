from PIL import Image

from integration.aggregate import aggregate
from integration.pipeline import analyze
from reports.pdf_report import build_pdf


def test_report_is_a_pdf(tmp_path):
    Image.new("RGB", (300, 200), "white").save(tmp_path / "a.png")
    result, images = analyze(tmp_path / "a.png", use_ocr=False)
    result["ocr"] = [{"text": "A <b> & B", "confidence": 0.9}]
    signature = {"distance": 0.1, "threshold": 0.2, "similar": True,
                 "assessment": "ok", "warning": "note"}
    pdf = build_pdf(result, images, signature, aggregate(result["copy_move"], signature))
    assert pdf.startswith(b"%PDF") and len(pdf) > 2000
