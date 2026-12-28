"""CEDAR indexing, writer-independent split and pair generation."""
import random
import re
from itertools import combinations, product
from pathlib import Path

FOLDERS = {"genuine": ("full_org", "original"), "forged": ("full_forg", "forgeries")}


def index_cedar(root):
    """Return {writer: {'genuine': [paths], 'forged': [paths]}}."""
    writers = {}
    for kind, (folder, prefix) in FOLDERS.items():
        directory = Path(root) / folder
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing folder: {directory}")
        pattern = re.compile(rf"{prefix}_(\d+)_(\d+)\.png", re.IGNORECASE)
        for path in sorted(directory.iterdir()):
            match = pattern.fullmatch(path.name)     # skips non-signature files
            if match:
                entry = writers.setdefault(int(match[1]), {"genuine": [], "forged": []})
                entry[kind].append(path)
    return writers


def split_writers(writers, seed=42, train=0.7, val=0.15):
    """Split by WRITER, so nobody appears in two sets."""
    ids = sorted(writers)
    random.Random(seed).shuffle(ids)
    a = round(len(ids) * train)
    b = a + round(len(ids) * val)
    return {"train": sorted(ids[:a]), "val": sorted(ids[a:b]), "test": sorted(ids[b:])}


def make_pairs(writers, ids, seed=42):
    """Balanced (path1, path2, label): 1 = both genuine, 0 = skilled forgery."""
    rng = random.Random(seed)
    pairs = []
    for writer in ids:
        positive = list(combinations(writers[writer]["genuine"], 2))
        negative = list(product(writers[writer]["genuine"], writers[writer]["forged"]))
        count = min(len(positive), len(negative))
        pairs += [(a, b, 1) for a, b in rng.sample(positive, count)]
        pairs += [(a, b, 0) for a, b in rng.sample(negative, count)]
    rng.shuffle(pairs)
    return pairs
