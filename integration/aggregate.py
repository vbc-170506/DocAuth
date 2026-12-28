"""Rule-based evidence aggregation. Scores are never averaged."""
CLEAR = "No significant suspicious evidence detected"
REVIEW = "Manual review recommended"
SUSPICIOUS = "Suspicious evidence found: manual verification needed"
LIMITATIONS = [
    "These are forensic indicators, not proof of forgery or authenticity.",
    "ELA, edge, wavelet and OCR outputs are shown for inspection and are not scored.",
    "Signature test FAR was 37%: a match does not show a signature is genuine.",
]


def aggregate(copy_move=None, signature=None):
    """copy_move: {'on_text': n, 'outside_text': n} or {'unclassified': n}."""
    suspicious, review = [], []
    if copy_move:
        if copy_move.get("outside_text"):
            suspicious.append(f"{copy_move['outside_text']} copy-move matches outside text")
        if copy_move.get("on_text"):
            review.append(f"{copy_move['on_text']} repeated-text matches")
        if copy_move.get("unclassified"):
            review.append(f"{copy_move['unclassified']} matches not checked against text")
    if signature:
        if "error" in signature:
            review.append(f"Signature check failed: {signature['error']}")
        elif not signature["similar"]:
            suspicious.append("Questioned signature differs from the reference")
    overall = SUSPICIOUS if suspicious else REVIEW if review else CLEAR
    return {"overall": overall, "evidence": suspicious + review,
            "limitations": LIMITATIONS}
