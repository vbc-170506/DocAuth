"""Usage: python run_analysis.py DOCUMENT [REFERENCE QUESTIONED]"""
import json
import sys
from pathlib import Path

from integration.pipeline import analyze
from preprocessing.image_loader import ImageLoadError

if len(sys.argv) not in (2, 4):
    raise SystemExit(__doc__)
try:
    result, _ = analyze(*sys.argv[1:])
except ImageLoadError as exc:
    raise SystemExit(f"Error: {exc}")
Path("results").mkdir(exist_ok=True)
Path("results/analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(result["overall"])
for line in result["evidence"]:
    print("-", line)
