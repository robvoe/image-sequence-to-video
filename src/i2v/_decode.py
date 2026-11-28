"""Decode a Source Image into oriented, opaque 8-bit sRGB pixels."""

import pathlib

import PIL.Image
import PIL.ImageOps

from ._errors import InvalidImageError

# Pass 2 streams `rgb24` frames, so every decode normalizes to the one 8-bit triple mode.
SRGB_MODE = "RGB"
# Transparent pixels are composited onto opaque black #000000 so they match the letterbox
# bars that aspect-ratio conforming later paints around the frame.
BACKGROUND_COLOR = (0, 0, 0)
OPAQUE_ALPHA = 255
# Modes carrying an explicit per-pixel alpha channel; palette transparency is detected
# separately through its `transparency` entry in `Image.info`.
ALPHA_MODES = frozenset({"RGBA", "LA"})
# High-bit-depth greyscale modes store samples up to 65535, which `convert("RGB")` would
# clip to white; they are scaled down to 8 bits before any colour conversion.
SIXTEEN_BIT_GREYSCALE_MODES = frozenset({"I", "I;16", "I;16B", "I;16L", "I;16N"})
# 65535 / 255 = 257 maps the full 16-bit range onto [0, 255].
SIXTEEN_BIT_SAMPLE_DIVISOR = 257
# `point` truncates the function's float result, so the half-step pins round-half-up:
# 32767 / 257 = 127.498 -> 127, 32768 / 257 = 127.502 -> 128.
SIXTEEN_BIT_ROUNDING_OFFSET = 0.5

# Fixed diagnostic categories keep Pillow's raw exception text out of user-facing
# messages while naming the offending path, which `--skip-invalid` relies on.
REASON_UNDECODABLE_IMAGE_DATA = "undecodable image data"
REASON_UNSAFE_IMAGE_DIMENSIONS = "unsafe image dimensions"

# Pillow raises distinct types for corrupt data, and every one must collapse into the
# fixed categories above:
# - `OSError`: truncated or unreadable pixel streams and `UnidentifiedImageError`;
# - `SyntaxError`: a PNG chunk stream misparsing pixel bytes after a corrupted IDAT length;
# - `ValueError`: malformed ancillary chunks, for example a pHYs length below nine bytes;
# - `DecompressionBombError`: header dimensions beyond the pixel limit, and it derives
#   from `Exception` rather than `OSError`.
DECODE_ERRORS = (OSError, SyntaxError, ValueError, PIL.Image.DecompressionBombError)


def decode_and_orient_image(image_path: pathlib.Path) -> PIL.Image.Image:
    """Decode one Source Image and return it oriented, opaque, and in 8-bit sRGB.

    Args:
        image_path: Path to the Source Image to decode.

    Returns:
        A standalone `"RGB"` image with the EXIF orientation applied and every
        transparent pixel composited onto opaque black. Embedded ICC profiles are
        deliberately not applied: samples are assumed to already be sRGB.

    Raises:
        InvalidImageError: The pixel data is corrupt or truncated, the file is not a
            decodable image, or its declared dimensions are unsafe.
    """
    oriented_image = _load_oriented_image(image_path)
    # Kept outside the decode boundary: an internal conversion bug must surface as
    # itself instead of being reported as corrupt input that `--skip-invalid` may drop.
    return _convert_to_srgb(oriented_image)


def _load_oriented_image(image_path: pathlib.Path) -> PIL.Image.Image:
    """Decode and orient one image, mapping bad-data failures to `InvalidImageError`."""
    try:
        with PIL.Image.open(image_path) as raw_image:
            # Force the pixel load inside the block so a truncated stream fails here and
            # the source handle closes on the success path as well as the failure path.
            raw_image.load()
            # Pillow's TIFF reader already applies the orientation at decode and drops the
            # tag, so `exif_transpose` leaves rotated TIFFs untouched instead of rotating twice.
            PIL.ImageOps.exif_transpose(raw_image, in_place=True)
            return raw_image
    except DECODE_ERRORS as error:
        reason = (
            REASON_UNSAFE_IMAGE_DIMENSIONS
            if isinstance(error, PIL.Image.DecompressionBombError)
            else REASON_UNDECODABLE_IMAGE_DATA
        )
        raise InvalidImageError(image_path, reason) from error


def _convert_to_srgb(image: PIL.Image.Image) -> PIL.Image.Image:
    """Return a standalone RGB image, compositing any transparency onto black."""
    srgb_source = _downscale_high_bit_depth_greyscale(image)
    if not _has_transparency(srgb_source):
        return srgb_source.convert(SRGB_MODE)
    return _composite_over_black(srgb_source.convert("RGBA"))


def _downscale_high_bit_depth_greyscale(image: PIL.Image.Image) -> PIL.Image.Image:
    """Return 16-bit greyscale samples scaled to the 8-bit range, other modes untouched."""
    if image.mode not in SIXTEEN_BIT_GREYSCALE_MODES:
        return image
    # `point` only accepts 32-bit "I" input, so the big/little-endian 16-bit modes are
    # widened first; `convert("I")` preserves their sample values.
    scaled_image = image.convert("I").point(
        lambda value: value / SIXTEEN_BIT_SAMPLE_DIVISOR + SIXTEEN_BIT_ROUNDING_OFFSET
    )
    return scaled_image.convert("L")


def _has_transparency(image: PIL.Image.Image) -> bool:
    """Return whether the image has an alpha channel or a palette transparency entry."""
    return image.mode in ALPHA_MODES or "transparency" in image.info


def _composite_over_black(rgba_image: PIL.Image.Image) -> PIL.Image.Image:
    """Return the RGBA image flattened onto an opaque black background as RGB."""
    background_image = PIL.Image.new(
        "RGBA",
        rgba_image.size,
        (*BACKGROUND_COLOR, OPAQUE_ALPHA),
    )
    return PIL.Image.alpha_composite(background_image, rgba_image).convert(SRGB_MODE)
