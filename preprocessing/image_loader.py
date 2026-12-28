"""Safe image loading. Never resizes: resizing destroys the traces ELA looks for."""
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from config.settings import ALLOWED_EXTENSIONS, MAX_PIXELS


class ImageLoadError(ValueError):
    """Raised with a message that is safe to show to the user."""


def load_image(path):
    """Return (RGB PIL image, info dict)."""
    path = Path(path)
    if not path.is_file():
        raise ImageLoadError(f"File not found: {path}")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise ImageLoadError("Only JPG, JPEG and PNG files are supported.")
    try:
        with Image.open(path) as img:
            fmt = img.format
            if fmt not in {"JPEG", "PNG", "MPO"}:
                raise ImageLoadError(f"File content is {fmt}, not JPEG or PNG.")
            if img.width * img.height > MAX_PIXELS:
                raise ImageLoadError("Image is too large.")
            img = ImageOps.exif_transpose(img)        # fix phone rotation
            if "A" in img.getbands() or "transparency" in img.info:
                rgba = img.convert("RGBA")            # transparent -> white
                white = Image.new("RGBA", rgba.size, "white")
                img = Image.alpha_composite(white, rgba)
            rgb = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageLoadError(f"Invalid or corrupted image: {path.name}") from exc
    info = {"name": path.name, "format": fmt, "width": rgb.width, "height": rgb.height}
    return rgb, info


def to_grayscale(image):
    return image.convert("L")
