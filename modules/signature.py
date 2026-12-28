"""Compare two signatures with the trained Siamese network."""
from functools import lru_cache
from pathlib import Path

import torch

from models.siamese import SiameseNet, to_tensor
from preprocessing.signature import preprocess_signature

MODEL_PATH = "models/siamese_cedar.pth"


@lru_cache(maxsize=1)
def load_model(path=MODEL_PATH):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Trained model not found: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SiameseNet(pretrained=False)
    model.load_state_dict(saved["state"])
    return model.eval(), float(saved["threshold"])


@torch.no_grad()
def compare_signatures(reference, questioned, model_path=MODEL_PATH):
    model, threshold = load_model(model_path)
    batch = torch.stack([to_tensor(preprocess_signature(p))
                         for p in (reference, questioned)])
    a, b = model(batch)
    distance = float(torch.dist(a, b))
    return {
        "distance": round(distance, 4),
        "threshold": round(threshold, 4),
        "similar": distance <= threshold,
        "assessment": ("Within match threshold (not proof of genuineness)"
                       if distance <= threshold else "Signatures differ: review manually"),
        "warning": "Test FAR was 37%: many skilled forgeries are accepted.",
    }
