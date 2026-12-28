"""Shared settings, kept in one place."""
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_PIXELS = 40_000_000      # reject extremely large images
ELA_QUALITY = 90             # JPEG quality used for recompression
ELA_SCALE = 15.0             # brightness amplification of differences
