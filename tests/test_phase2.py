import numpy as np
import pytest
from PIL import Image, ImageDraw

from modules.ela import perform_ela
from preprocessing.image_loader import ImageLoadError, load_image


def sample():
    img = Image.new("RGB", (200, 100), "white")
    ImageDraw.Draw(img).text((20, 40), "Total: 5000", fill="black")
    return img


def test_load_transparent_png(tmp_path):
    Image.new("RGBA", (10, 10), (0, 0, 0, 0)).save(tmp_path / "a.png")
    img, info = load_image(tmp_path / "a.png")
    assert img.mode == "RGB" and img.getpixel((0, 0)) == (255, 255, 255)
    assert info["width"] == 10


@pytest.mark.parametrize("name", ["missing.png", "broken.jpg", "notes.txt"])
def test_bad_files(tmp_path, name):
    if name != "missing.png":
        (tmp_path / name).write_text("not an image")
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / name)


def test_ela_output_and_scale():
    low, stats = perform_ela(sample(), scale=1)
    high, _ = perform_ela(sample(), scale=20)
    assert low.size == (200, 100)
    assert np.asarray(high).mean() >= np.asarray(low).mean()
    assert stats["max_difference"] > 0


@pytest.mark.parametrize("kwargs", [{"quality": 0}, {"quality": 101}, {"scale": 0}])
def test_ela_bad_settings(kwargs):
    with pytest.raises(ValueError):
        perform_ela(sample(), **kwargs)
