"""Usage: python run_textaware.py IMAGE"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from modules.copy_move import detect_copy_move
from modules.ocr import extract_text
from modules.text_filter import split_matches
from preprocessing.image_loader import load_image

image, _ = load_image(sys.argv[1])
matches = detect_copy_move(image)["matches"]
other, text = split_matches(matches, extract_text(image))

out = image.copy()
draw = ImageDraw.Draw(out)
for group, colour in ((text, "yellow"), (other, "red")):
    for a, b in group:
        draw.line([tuple(map(float, a)), tuple(map(float, b))], fill=colour, width=2)
Path("results").mkdir(exist_ok=True)
out.save(Path("results") / f"{Path(sys.argv[1]).stem}_textaware.png")

print(f"Matches on printed text (review manually): {len(text)}")
print(f"Matches outside text (suspicious): {len(other)}")
