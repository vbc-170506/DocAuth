"""Build the DocAuth PDF report with ReportLab."""
import hashlib
import io
import json
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

STYLES = getSampleStyleSheet()
FIGURES = [("original", "Input document"), ("ela", "Error Level Analysis"),
           ("edges", "Edge map"), ("wavelet_LL", "Wavelet LL"),
           ("wavelet_LH", "Wavelet LH"), ("wavelet_HL", "Wavelet HL"),
           ("wavelet_HH", "Wavelet HH"), ("copy_move", "Copy-move matches"),
           ("signature_crop", "Signature cropped from the document")]


def text(value, style="BodyText"):
    return Paragraph(escape(str(value)), STYLES[style])


def table(rows, widths):
    out = Table([[text(cell) for cell in row] for row in rows], colWidths=widths, repeatRows=1)
    out.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, "grey"),
                             ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return out


def figure(picture, caption):
    if not isinstance(picture, PILImage.Image):
        picture = PILImage.fromarray(picture)
    picture = picture.copy()
    picture.thumbnail((1200, 1200))
    buffer = io.BytesIO()
    picture.save(buffer, "PNG")
    buffer.seek(0)
    ratio = min(16 * cm / picture.width, 10 * cm / picture.height)
    return KeepTogether([text(caption, "Heading3"),
                         Image(buffer, picture.width * ratio, picture.height * ratio)])


def build_pdf(result, images, signature, summary):
    """Return the report as bytes."""
    content = json.dumps([result, signature], sort_keys=True, default=str)
    analysis_id = hashlib.sha256(content.encode()).hexdigest()[:10].upper()
    story = [
        text("DocAuth – Document Forgery Detection and Analysis", "Title"),
        text(f"Analysis ID: {analysis_id}"),
        text(f"Generated: {datetime.now():%d-%m-%Y %H:%M}"),
        text("Combined assessment", "Heading2"),
        text(summary["overall"], "Heading3"),
    ]
    story += [text(f"- {line}") for line in summary["evidence"]]

    if result:
        info, ela, copied = result["input"], result["ela"], result["copy_move"]
        story += [
            text("Input image", "Heading2"),
            text(f"{info['name']}, {info['format']}, {info['width']} x {info['height']} pixels"),
            text("Module findings", "Heading2"),
            text(f"ELA: mean difference {ela['mean_difference']:.3f}, 95th percentile "
                 f"{ela['p95_difference']:.1f}, maximum {ela['max_difference']} (not scored)."),
            text("Edge and wavelet maps: shown below for visual inspection (not scored)."),
            text("Copy-move: " + ", ".join(
                f"{key.replace('_', ' ')}: {copied[key]}"
                for key in ("outside_text", "on_text", "unclassified") if key in copied)
                + f"; marked regions: {len(copied['regions'])}."),
        ]

    story.append(text("Signature verification", "Heading2"))
    if not signature:
        story.append(text("Not performed."))
    elif "error" in signature:
        story.append(text(f"Not completed: {signature['error']}"))
    else:
        story += [text(f"Distance {signature['distance']}, threshold {signature['threshold']}. "
                       f"{signature['assessment']}."), text(signature["warning"])]
        metrics_file = Path("models/siamese_cedar.json")
        if metrics_file.is_file():
            test = json.loads(metrics_file.read_text())["test"]
            story.append(text("Model test results on CEDAR (unseen writers):"))
            story.append(table([["Metric", "Value"]] + [[k, v] for k, v in test.items()],
                               [5 * cm, 4 * cm]))

    story.append(text("Extracted text (OCR)", "Heading2"))
    if result and result["ocr"]:
        story.append(table([["Text", "Confidence"]] +
                           [[r["text"], f"{r['confidence']:.2f}"] for r in result["ocr"]],
                           [13 * cm, 3 * cm]))
    else:
        story.append(text("No text extracted."))

    story.append(text("Visual evidence", "Heading2"))
    story += [figure(images[key], caption) for key, caption in FIGURES if key in images]

    story += [Spacer(1, 0.5 * cm), text("Limitations and disclaimer", "Heading2")]
    story += [text(f"- {line}") for line in summary["limitations"]]
    story.append(text("- Copy-move accuracy has not been measured on a benchmark dataset."))

    output = io.BytesIO()
    SimpleDocTemplate(output, pagesize=A4, title="DocAuth report").build(story)
    return output.getvalue()
