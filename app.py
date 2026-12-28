"""DocAuth dashboard. Run: streamlit run app.py"""
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import streamlit as st

from integration.aggregate import LIMITATIONS, aggregate
from integration.pipeline import analyze
from modules.ela import perform_ela
from modules.ocr import draw_boxes

TYPES = ["jpg", "jpeg", "png"]


@contextmanager
def saved(*uploads):
    """Write uploads to temporary files, deleted afterwards."""
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for i, upload in enumerate(uploads):
            path = Path(folder) / f"file{i}{Path(upload.name).suffix.lower()}"
            path.write_bytes(upload.getvalue())
            paths.append(path)
        yield paths


st.set_page_config(page_title="DocAuth", layout="wide")
st.title("DocAuth – Document Forgery Detection and Analysis")

with st.sidebar:
    st.header("Uploads")
    document = st.file_uploader("Document image", TYPES)
    reference = st.file_uploader("Reference signature", TYPES)
    questioned = st.file_uploader("Questioned signature", TYPES)
    use_ocr = st.checkbox("Run OCR", value=True)
    run = st.button("Analyse", type="primary")

# Forget old results when the inputs change
key = (tuple(getattr(f, "file_id", None) for f in (document, reference, questioned)), use_ocr)
if st.session_state.get("key") != key:
    st.session_state.update(key=key, doc=None, sig=None)

if run:
    if not document and not (reference and questioned):
        st.warning("Upload a document, or both signatures.")
    if bool(reference) != bool(questioned):
        st.warning("Signature verification needs both signatures.")
    if document:
        try:
            with st.spinner("Analysing document..."), saved(document) as paths:
                result, images = analyze(paths[0], use_ocr=use_ocr)
            result["input"]["name"] = document.name
            st.session_state.doc = (result, images)
        except Exception as exc:
            st.error(f"Document analysis failed: {exc}")
    if reference and questioned:
        try:
            from modules.signature import compare_signatures
            with st.spinner("Comparing signatures..."), saved(reference, questioned) as paths:
                st.session_state.sig = compare_signatures(*paths)
        except Exception as exc:
            st.session_state.sig = {"error": str(exc)}

doc, sig = st.session_state.doc, st.session_state.sig
home, forensic, copy_tab, sign, combined = st.tabs(
    ["Home", "Forensic analysis", "Copy-move", "Signature", "Combined results"])

with home:
    st.write("Upload files in the sidebar, then press **Analyse**.")
    for line in LIMITATIONS:
        st.info(line)

with forensic:
    if not doc:
        st.write("No document analysed yet.")
    else:
        result, images = doc
        quality = st.slider("ELA JPEG quality", 50, 100, 90)
        scale = st.slider("ELA brightness scale", 1, 50, 15)
        left, right = st.columns(2)
        left.image(images["original"], caption="Original")
        right.image(perform_ela(images["original"], quality, scale)[0], caption="ELA map")
        st.image(images["edges"], caption="Edge map")
        columns = st.columns(4)
        for column, name in zip(columns, ["LL", "LH", "HL", "HH"]):
            column.image(images[f"wavelet_{name}"], caption=name)
        if result["ocr"]:
            st.image(draw_boxes(images["original"], result["ocr"]), caption="OCR regions")
            st.dataframe([{"text": r["text"], "confidence": r["confidence"], "box": str(r["box"])}
                          for r in result["ocr"]])
        else:
            st.write("No OCR text (OCR off, or nothing found).")

with copy_tab:
    if not doc:
        st.write("No document analysed yet.")
    else:
        result, images = doc
        st.image(images["copy_move"], caption="Matched keypoints and regions (review, not proof)")
        st.json(result["copy_move"])

with sign:
    if not sig:
        st.write("No signatures compared yet.")
    elif "error" in sig:
        st.error(sig["error"])
    else:
        left, right = st.columns(2)
        left.image(reference, caption="Reference")
        right.image(questioned, caption="Questioned")
        st.metric("Distance (lower = more alike)", sig["distance"])
        st.write(f"Threshold: {sig['threshold']}. {sig['assessment']}")
        st.warning(sig["warning"])

with combined:
    if not doc and not sig:
        st.write("Nothing analysed yet.")
    else:
        summary = aggregate(doc[0]["copy_move"] if doc else None, sig)
        st.subheader(summary["overall"])
        for line in summary["evidence"]:
            st.write("-", line)
        if not doc:
            st.caption("No document was analysed.")
        if not sig:
            st.caption("No signatures were compared.")
        report = {"document": doc[0] if doc else None, "signature": sig}
        report.update(summary)
        if report["document"]:
            report["document"] = {k: v for k, v in doc[0].items()
                                  if k not in ("overall", "evidence", "limitations", "signature")}
        st.download_button("Download results (JSON)", json.dumps(report, indent=2),
                           "docauth_results.json", "application/json")
