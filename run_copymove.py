"""Usage: python run_copymove.py IMAGE [--mask GROUND_TRUTH]"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from modules.copy_move import detect_copy_move, draw_result, mask_metrics
from preprocessing.image_loader import ImageLoadError, load_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--mask")
    args = parser.parse_args()
    try:
        image, _ = load_image(args.image)
        truth = np.array(load_image(args.mask)[0].convert("L")) if args.mask else None
    except ImageLoadError as exc:
        raise SystemExit(f"Error: {exc}")

    result = detect_copy_move(image)
    out = Path("results")
    out.mkdir(exist_ok=True)
    stem = Path(args.image).stem
    Image.fromarray(draw_result(image, result)).save(out / f"{stem}_copymove.png")
    Image.fromarray(result["mask"]).save(out / f"{stem}_mask.png")
    print(f"Candidate pairs: {result['candidates']}, consistent: {len(result['matches'])}")
    print("Possible copied regions found" if result["detected"]
          else "No significant suspicious evidence detected")
    if truth is not None:
        print(mask_metrics(result["mask"], truth))


if __name__ == "__main__":
    main()
