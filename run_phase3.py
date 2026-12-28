"""Usage: python run_phase3.py IMAGE [--no-ocr]"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from modules.edges import detect_edges
from modules.ocr import draw_boxes, extract_text
from modules.wavelets import haar_decompose, to_display
from preprocessing.image_loader import ImageLoadError, load_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--no-ocr", action="store_true")
    args = parser.parse_args()
    try:
        image, _ = load_image(args.image)
    except ImageLoadError as exc:
        raise SystemExit(f"Error: {exc}")

    out = Path("results")
    out.mkdir(exist_ok=True)
    stem = Path(args.image).stem

    Image.fromarray(detect_edges(image)).save(out / f"{stem}_edges.png")

    bands = haar_decompose(image)
    height, width = bands["LL"].shape
    grid = Image.new("L", (width * 2, height * 2))
    for index, (name, band) in enumerate(bands.items()):
        tile = Image.fromarray(to_display(band, name))
        ImageDraw.Draw(tile).text((5, 5), name, fill=255)
        grid.paste(tile, ((index % 2) * width, (index // 2) * height))
    grid.save(out / f"{stem}_wavelets.png")
    print("Saved edge map and wavelet grid in results/")

    if not args.no_ocr:
        results = extract_text(image)
        draw_boxes(image, results).save(out / f"{stem}_ocr.png")
        (out / f"{stem}_ocr.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        for item in results:
            print(f"{item['confidence']:.2f}  {item['text']!a}")
        print(f"{len(results)} text regions found")


if __name__ == "__main__":
    main()
