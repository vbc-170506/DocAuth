# DocAuth - Document Forgery Detection and Analysis

Status: Phase 1 (setup) and Phase 2 (preprocessing, ELA).

## Setup (Python 3.10 or 3.11), run inside this folder
Windows (PowerShell):

    py -3.11 -m venv .venv
    .venv\Scripts\Activate.ps1

Linux / macOS:

    python3.11 -m venv .venv
    source .venv/bin/activate

Then:

    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Test and run
    python -m pytest -v
    python run_ela.py path/to/document.jpg --quality 90 --scale 15

Output: results/<name>_ela.png (original left, ELA map right).
