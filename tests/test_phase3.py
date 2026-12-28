import numpy as np
import pytest
from PIL import Image, ImageDraw

from modules.edges import detect_edges
from modules.ocr import draw_boxes, extract_text
from modules.wavelets import haar_decompose, to_display


def sample():
    img = Image.new("RGB", (101, 80), "white")
    ImageDraw.Draw(img).rectangle((20, 20, 60, 50), fill="black")
    return img


def test_edges():
    edges = detect_edges(sample())
    assert edges.shape == (80, 101) and edges.max() == 255
    assert detect_edges(Image.new("RGB", (50, 50), "white")).max() == 0


def test_edges_bad_blur():
    with pytest.raises(ValueError):
        detect_edges(sample(), blur=4)


def test_wavelets():
    bands = haar_decompose(sample())
    assert list(bands) == ["LL", "LH", "HL", "HH"]
    assert bands["LL"].shape == (40, 51)
    assert to_display(np.zeros((4, 4)), "HH").max() == 0


class FakeReader:
    """Stands in for EasyOCR so tests need no model download."""
    def readtext(self, array):
        return [([[1, 1], [30, 1], [30, 10], [1, 10]], "Total", 0.9)]


def test_ocr_format_and_boxes():
    results = extract_text(sample(), reader=FakeReader())
    assert results[0]["text"] == "Total" and results[0]["confidence"] == 0.9
    assert draw_boxes(sample(), results).getpixel((15, 1)) == (0, 128, 0)
