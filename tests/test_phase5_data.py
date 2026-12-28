import numpy as np
import pytest
from PIL import Image, ImageDraw

from preprocessing.signature import preprocess_signature
from training.cedar import index_cedar, make_pairs, split_writers


@pytest.fixture
def fake_cedar(tmp_path):
    for folder, prefix in (("full_org", "original"), ("full_forg", "forgeries")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "Thumbs.db").write_text("x")
        for writer in range(1, 11):
            for n in range(1, 4):
                (tmp_path / folder / f"{prefix}_{writer}_{n}.png").touch()
    return tmp_path


def test_split_and_pairs(fake_cedar):
    writers = index_cedar(fake_cedar)
    split = split_writers(writers)
    train, val, test = (set(split[k]) for k in ("train", "val", "test"))
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(range(1, 11))
    pairs = make_pairs(writers, split["train"])
    assert sum(p[2] for p in pairs) == len(pairs) / 2
    for a, b, _ in pairs:                      # both files from one writer
        assert a.name.split("_")[1] == b.name.split("_")[1]


def test_preprocess(tmp_path):
    img = Image.new("L", (300, 100), 240)
    ImageDraw.Draw(img).line((30, 50, 250, 60), fill=20, width=4)
    img.save(tmp_path / "s.png")
    out = preprocess_signature(tmp_path / "s.png")
    assert out.shape == (224, 224) and out[0, 0] == 255 and out.min() < 100
    Image.new("L", (50, 50), 255).save(tmp_path / "blank.png")
    with pytest.raises(ValueError):
        preprocess_signature(tmp_path / "blank.png")
