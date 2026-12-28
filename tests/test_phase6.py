import json

from PIL import Image

from integration.aggregate import CLEAR, REVIEW, SUSPICIOUS, aggregate
from integration.pipeline import analyze


def test_rules():
    assert aggregate()["overall"] == CLEAR
    assert aggregate({"on_text": 3, "outside_text": 0})["overall"] == REVIEW
    assert aggregate({"outside_text": 9})["overall"] == SUSPICIOUS
    assert aggregate(signature={"similar": False})["overall"] == SUSPICIOUS
    # a signature "match" must not cancel other evidence
    assert aggregate({"outside_text": 9}, {"similar": True})["overall"] == SUSPICIOUS


def test_pipeline_is_json_ready(tmp_path):
    Image.new("RGB", (200, 150), "white").save(tmp_path / "a.png")
    result, images = analyze(tmp_path / "a.png", use_ocr=False)
    json.dumps(result)
    assert result["overall"] == CLEAR and "wavelet_HH" in images
