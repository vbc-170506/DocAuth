import numpy as np
from PIL import Image

from modules.copy_move import detect_copy_move, mask_metrics


def texture():
    small = np.random.default_rng(1).integers(0, 256, (100, 125), np.uint8)
    return np.array(Image.fromarray(small).resize((500, 400)))


def test_finds_copied_block():
    img = texture()
    img[220:340, 320:440] = img[40:160, 50:170]
    truth = np.zeros_like(img)
    truth[220:340, 320:440] = truth[40:160, 50:170] = 255
    result = detect_copy_move(Image.fromarray(img))
    assert result["detected"]
    assert mask_metrics(result["mask"], truth)["iou"] > 0.3


def test_clean_and_blank_images():
    assert not detect_copy_move(Image.fromarray(texture()))["detected"]
    assert not detect_copy_move(Image.new("RGB", (200, 200), "white"))["detected"]


def test_metrics():
    mask = np.zeros((4, 4), np.uint8)
    mask[:2] = 255
    assert mask_metrics(mask, mask)["iou"] == 1.0
    assert mask_metrics(np.zeros_like(mask), mask)["f1"] == 0.0


def test_rotated_copy_with_overlapping_columns():
    img = texture()
    img[220:340, 60:180] = np.rot90(img[40:160, 50:170])
    result = detect_copy_move(Image.fromarray(img))
    assert result["detected"] and result["moved"]
