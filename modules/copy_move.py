"""Copy-move detection with ORB matching and RANSAC."""
import cv2
import numpy as np


def candidate_pairs(points, descriptors, ratio, max_distance, min_separation):
    """Match the image against itself and keep strong, far-apart pairs."""
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = set()
    for i, found in enumerate(matcher.knnMatch(descriptors, descriptors, k=4)):
        others = [m for m in found if m.trainIdx != i        # no self-match
                  and np.linalg.norm(points[i] - points[m.trainIdx]) >= min_separation]
        if len(others) < 2:
            continue
        best, second = others[0], others[1]
        if best.distance > max_distance or best.distance >= ratio * second.distance:
            continue
        a, b = tuple(points[i]), tuple(points[best.trainIdx])
        pairs.update({(a, b), (b, a)})                       # keep both directions
    return sorted(pairs)


def detect_copy_move(image, ratio=0.75, max_distance=50, min_separation=40,
                     min_inliers=8, radius=20):
    """PIL image -> dict with 'detected', 'mask', 'matches', 'boxes', 'candidates'."""
    cv2.setRNGSeed(0)                                        # repeatable RANSAC
    gray = np.array(image.convert("L"))
    orb = cv2.ORB_create(nfeatures=20000, fastThreshold=10)
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    pairs = []
    if descriptors is not None and len(keypoints) > 4:
        points = np.float32([k.pt for k in keypoints])
        pairs = candidate_pairs(points, descriptors, ratio, max_distance, min_separation)

    matches, moved, remaining = [], [], list(pairs)
    for _ in range(3):                                       # up to 3 copied regions
        if len(remaining) < min_inliers:
            break
        src = np.float32([p[0] for p in remaining])
        dst = np.float32([p[1] for p in remaining])
        model, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3)
        if model is None or inliers.sum() < min_inliers:
            break
        keep = inliers.ravel().astype(bool)
        chosen = [p for p, k in zip(remaining, keep) if k]
        matches += chosen
        angle = np.degrees(np.arctan2(model[1, 0], model[0, 0]))
        if abs(angle) > 15 or abs(np.hypot(model[0, 0], model[1, 0]) - 1) > 0.15:
            moved += chosen                                  # rotated or resized
        used = set(chosen) | {(b, a) for a, b in chosen}
        remaining = [p for p in remaining if p not in used]

    mask = np.zeros(gray.shape, np.uint8)
    for pair in matches:
        for x, y in pair:
            cv2.circle(mask, (int(x), int(y)), radius, 255, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return {"detected": bool(matches), "mask": mask, "matches": matches,
            "boxes": [cv2.boundingRect(c) for c in contours], "candidates": len(pairs) // 2, "moved": moved}


def draw_result(image, result):
    out = np.array(image.convert("RGB"))
    moved = set(result["moved"])
    for a, b in result["matches"]:
        cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 160, 255), 1)
    for a, b in moved:                       # rotated or resized copies stand out
        cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 0, 0), 2)
    if not moved:
        for x, y, w, h in result["boxes"]:
            cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 0), 2)
    return out


def mask_metrics(predicted, truth):
    """Pixel-level precision, recall, F1 and IoU."""
    if predicted.shape != truth.shape:
        raise ValueError("mask sizes differ")
    p, t = predicted > 0, truth > 127
    tp, fp, fn = (p & t).sum(), (p & ~t).sum(), (~p & t).sum()
    div = lambda a, b: float(a / b) if b else 0.0
    return {"precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "f1": div(2 * tp, 2 * tp + fp + fn), "iou": div(tp, tp + fp + fn)}
