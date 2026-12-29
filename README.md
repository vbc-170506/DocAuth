# DocAuth - Document Forgery Detection and Analysis

Forensic indicators for document images. Results need manual verification and
are not proof of forgery or authenticity.

## Modules
- ELA, Canny edges, Haar wavelets and EasyOCR (shown for inspection, not scored)
- Copy-move detection: ORB matching and RANSAC, with OCR-aware handling of text
- Signature verification: Siamese EfficientNet-B0, contrastive loss. The
  questioned signature is cropped from above a "Signature" label
- Rule-based result integration, Streamlit dashboard, ReportLab PDF report

## Setup (Python 3.11)
    python -m venv .venv
    source .venv/Scripts/activate     # Git Bash on Windows
    pip install -r requirements.txt

## Run
    python -m pytest -q
    streamlit run app.py

## Signature model
Model files (*.pth) are not stored in Git. Place siamese_cedar.pth in models/,
or train it on a GPU with CEDAR in data/cedar/signatures:

    python -m training.train_siamese

## Signature results (CEDAR, writer-independent: 38 train, 8 val, 9 test)
| Metric    | Test   |
|-----------|--------|
| Accuracy  | 0.7375 |
| Precision | 0.6951 |
| Recall    | 0.8462 |
| F1        | 0.7633 |
| ROC-AUC   | 0.8292 |
| FAR       | 0.3712 |
| FRR       | 0.1538 |
| EER       | 0.2629 |

The threshold was chosen on validation writers.

## Limitations
- The signature model accepts many skilled forgeries, and it was trained on
  scans, so phone photos may give unreliable results.
- Repeated printed text causes copy-move matches. A copy at the same size and
  angle on text is only marked for review.
- Copy-move accuracy has not been measured on a benchmark dataset.
- Signature cropping needs a printed "Signature" label below the signature.
- OCR can misread characters and rotated text.

## Future work
Benchmark copy-move on CoMoFoD/COVERAGE, improve the signature model, score
ELA with a validated method, and add an API backend.
