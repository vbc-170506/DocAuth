"""Train on CEDAR. Run: python -m training.train_siamese [--smoke]"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from torch.utils.data import DataLoader, Dataset

from models.siamese import SiameseNet, contrastive_loss, to_tensor
from preprocessing.signature import preprocess_signature
from training.cedar import index_cedar, make_pairs, split_writers


class Pairs(Dataset):
    def __init__(self, pairs, cache):
        self.pairs, self.cache = pairs, cache

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        a, b, label = self.pairs[i]
        return to_tensor(self.cache[a]), to_tensor(self.cache[b]), float(label)


def equal_error_rate(labels, distances):
    """Return (EER, distance threshold). Positive class = genuine."""
    far, tpr, thresholds = roc_curve(labels, -distances, drop_intermediate=False)
    i = np.argmin(np.abs(far - (1 - tpr)))
    return float((far[i] + 1 - tpr[i]) / 2), float(-thresholds[i])


def evaluate(labels, distances, threshold):
    predicted = (distances <= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0)
    values = {
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision, "recall": recall, "f1": f1,
        "roc_auc": roc_auc_score(labels, -distances),
        "far": predicted[labels == 0].mean(),          # forgeries accepted
        "frr": 1 - predicted[labels == 1].mean(),      # genuine rejected
        "eer": equal_error_rate(labels, distances)[0],
    }
    return {k: round(float(v), 4) for k, v in values.items()}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels, distances = [], []
    for a, b, y in loader:
        d = torch.nn.functional.pairwise_distance(model(a.to(device)), model(b.to(device)))
        distances += d.cpu().tolist()
        labels += y.tolist()
    return np.array(labels).astype(int), np.array(distances)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/cedar/signatures")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--pairs-per-epoch", type=int, default=8000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", default="models/siamese_cedar.pth")
    parser.add_argument("--smoke", action="store_true", help="tiny trial run")
    args = parser.parse_args()
    random.seed(42)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    writers = index_cedar(args.data)
    split = split_writers(writers)
    pairs = {name: make_pairs(writers, ids) for name, ids in split.items()}
    if args.smoke:
        args.epochs, args.pairs_per_epoch, args.batch = 1, 8, 4
        pairs = {name: p[:16] for name, p in pairs.items()}
    cache = {path: preprocess_signature(path)
             for p in pairs.values() for pair in p for path in pair[:2]}
    loader = lambda p, **kw: DataLoader(Pairs(p, cache), batch_size=args.batch, **kw)

    model = SiameseNet(pretrained=not args.smoke).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        subset = random.sample(pairs["train"],
                               min(args.pairs_per_epoch, len(pairs["train"])))
        total = 0.0
        for a, b, y in loader(subset, shuffle=True):
            optimiser.zero_grad()
            both = model(torch.cat([a, b]).to(device))
            first, second = both.chunk(2)
            loss = contrastive_loss(first, second, y.float().to(device))
            loss.backward()
            optimiser.step()
            total += loss.item() * len(y)
        labels, distances = predict(model, loader(pairs["val"]), device)
        eer, threshold = equal_error_rate(labels, distances)
        print(f"epoch {epoch}: loss {total / len(subset):.4f}, val EER {eer:.4f}")
        if eer < best:                               # keep the best on validation
            best = eer
            torch.save({"state": model.state_dict(), "threshold": threshold}, args.out)

    saved = torch.load(args.out, map_location=device, weights_only=True)
    model.load_state_dict(saved["state"])
    labels, distances = predict(model, loader(pairs["test"]), device)
    metrics = evaluate(labels, distances, saved["threshold"])   # test used once
    print("Threshold (from validation):", round(saved["threshold"], 4))
    print("Test metrics:", json.dumps(metrics, indent=2))
    Path(args.out).with_suffix(".json").write_text(json.dumps(
        {"threshold": saved["threshold"], "test": metrics, "smoke": args.smoke}, indent=2))


if __name__ == "__main__":
    main()
