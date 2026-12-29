from PIL import Image

from modules.signature_crop import find_signature, is_signature_label


def test_crop_above_label():
    img = Image.new("RGB", (400, 300), "white")
    label = {"text": "Student Signature", "box": [[200, 200], [350, 200], [350, 230], [200, 230]]}
    assert find_signature(img, [label]).size == (150, 90)
    assert find_signature(img, []) is None


def test_label_survives_ocr_slips():
    assert is_signature_label("Student Signalure")
    assert not is_signature_label("Student Identity Card")


def test_neighbouring_text_is_blanked():
    img = Image.new("RGB", (400, 300), "white")
    img.paste((0, 0, 0), (150, 155, 210, 175))      # phone number spilling into the crop
    label = {"text": "Signature", "box": [[200, 200], [350, 200], [350, 230], [200, 230]]}
    number = {"text": "99088", "box": [[20, 150], [210, 150], [210, 180], [20, 180]]}
    assert find_signature(img, [label, number]).getpixel((5, 50)) == (255, 255, 255)
