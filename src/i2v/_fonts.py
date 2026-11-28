"""Load the bundled monospace font that frame overlays are rendered with."""

import functools
import importlib.resources
import io

import PIL.ImageFont

# Bundled font file inside the ``i2v.assets`` package; resolving it through
# importlib.resources keeps the loader working from an installed wheel.
FONT_ASSET_NAME = "DejaVuSansMono.ttf"
# FreeType needs at least one pixel of em size; anything smaller cannot render.
MIN_PIXEL_SIZE = 1
# Overlays use only a handful of sizes, so a small bounded cache keeps every
# distinct size warm without retaining an unbounded number of font objects.
FONT_CACHE_MAX_SIZE = 32


def load_monospace_font(pixel_size: int) -> PIL.ImageFont.FreeTypeFont:
    """Load the bundled monospace font at the given pixel size.

    Args:
        pixel_size: Em size of the font in pixels.

    Returns:
        The cached FreeType font for that size.

    Raises:
        ValueError: If pixel_size is below 1.
    """
    if pixel_size < MIN_PIXEL_SIZE:
        raise ValueError(f"pixel_size must be at least {MIN_PIXEL_SIZE} px, received {pixel_size}")
    return _load_cached_font(pixel_size)


@functools.lru_cache(maxsize=FONT_CACHE_MAX_SIZE)
def _load_cached_font(pixel_size: int) -> PIL.ImageFont.FreeTypeFont:
    asset = importlib.resources.files("i2v.assets").joinpath(FONT_ASSET_NAME)
    return PIL.ImageFont.truetype(io.BytesIO(asset.read_bytes()), size=pixel_size)
