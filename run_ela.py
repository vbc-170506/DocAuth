"""Usage: python run_ela.py IMAGE [--quality 90] [--scale 15]"""
import argparse
from pathlib import Path

from PIL import Image

from config.settings import ELA_QUALITY, ELA_SCALE
from modules.ela import perform_ela
from preprocessing.image_loader import ImageLoadError, load_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--quality", type=int, default=ELA_QUALITY)
    parser.add_argument("--scale", type=float, default=ELA_SCALE)
    args = parser.parse_args()
    try:
        image, info = load_image(args.image)
        ela, stats = perform_ela(image, args.quality, args.scale)
    except (ImageLoadError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}")

    side = Image.new("RGB", (image.width * 2, image.height))
    side.paste(image, (0, 0))
    side.paste(ela, (image.width, 0))
    out = Path("results") / f"{Path(args.image).stem}_ela.png"
    out.parent.mkdir(exist_ok=True)
    side.save(out)
    print(info)
    print(stats)
    print(f"Saved: {out}")
    print("Note: ELA is a forensic indicator, not proof of tampering.")


if __name__ == "__main__":
    main()
