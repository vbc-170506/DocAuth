"""Check CEDAR, save the writer split and a preprocessing preview."""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from preprocessing.signature import preprocess_signature
from training.cedar import index_cedar, make_pairs, split_writers

writers = index_cedar("data/cedar/signatures")
bad = {w: (len(v["genuine"]), len(v["forged"])) for w, v in writers.items()
       if (len(v["genuine"]), len(v["forged"])) != (24, 24)}
print(f"Writers: {len(writers)}; writers without 24+24: {bad or 'none'}")

unreadable = []
for entry in writers.values():
    for path in entry["genuine"] + entry["forged"]:
        try:
            preprocess_signature(path)
        except ValueError:
            unreadable.append(path.name)
print(f"Unreadable images: {unreadable or 'none'}")

split = split_writers(writers)
Path("config/cedar_split.json").write_text(json.dumps(split, indent=2))
for name, ids in split.items():
    print(f"{name}: {len(ids)} writers, {len(make_pairs(writers, ids))} pairs")

first = writers[min(writers)]
samples = first["genuine"][:3] + first["forged"][:3]
row = np.hstack([preprocess_signature(p) for p in samples])
Path("results").mkdir(exist_ok=True)
Image.fromarray(row).save("results/signature_preview.png")
