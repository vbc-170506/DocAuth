"""Usage: python run_signature.py REFERENCE QUESTIONED"""
import sys

from modules.signature import compare_signatures

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
try:
    print(compare_signatures(sys.argv[1], sys.argv[2]))
except (FileNotFoundError, ValueError) as exc:
    raise SystemExit(f"Error: {exc}")
