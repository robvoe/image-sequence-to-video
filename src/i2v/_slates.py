"""Render the synthetic Gap Slate frames inserted at each Temporal Gap."""

import dataclasses

import PIL.Image
import PIL.ImageDraw

from ._fonts import load_monospace_font
from ._localization import format_gap_slate_header, format_gap_slate_range
from ._models import FrameDimensions, Language, TemporalGap

OUTPUT_IMAGE_MODE = "RGB"
# Spec §4.5 pins the Gap Slate background to #141414 so a slate reads as a
# deliberate pause instead of a decode failure.
BACKGROUND_COLOUR: tuple[int, int, int] = (20, 20, 20)
# A near-white grey keeps every antialiased glyph step far above the background
# while avoiding the halo pure white picks up on a dark surface.
FOREGROUND_COLOUR: tuple[int, int, int] = (235, 235, 235)

# Both base sizes follow spec §4.5's short-edge scaling, so the slate keeps the
# same visual weight at every output resolution.
HEADER_FONT_RATIO = 0.05
RANGE_FONT_RATIO = 0.03
# 2% of the short edge separates the two lines; the clamp guarantees at least one
# background row between them, which keeps them readable as two lines.
LINE_GAP_RATIO = 0.02
MINIMUM_LINE_GAP_PIXELS = 1
# 10% of the short edge per side is a generous breathing margin that also forces a
# long range line to scale down on narrow portrait canvases instead of running
# into the frame edge.
SIDE_MARGIN_RATIO = 0.10
# FreeType needs at least one pixel of em size, so this is the hard floor of the
# fit-down search.
MINIMUM_FONT_PIXELS = 1
# A canvas narrower than its margins still has to offer a positive width budget.
MINIMUM_TEXT_WIDTH_PIXELS = 1


@dataclasses.dataclass(frozen=True, slots=True)
class _LineMetrics:
    """Measure the ink box that one Gap Slate line occupies at its fitted font size."""

    text: str
    pixel_size: int
    ink_offset_x: int
    ink_offset_y: int
    ink_width: int
    ink_height: int


def render_gap_slate_frame(
    gap: TemporalGap,
    target_dimensions: FrameDimensions,
    language: Language,
) -> bytes:
    """Render one Gap Slate frame on a dark background with two centred text lines.

    Args:
        gap: The Temporal Gap whose skipped duration and boundary timestamps are shown.
        target_dimensions: The output canvas the slate is rendered to.
        language: Localization language of both text lines.

    Returns:
        The frame as raw `rgb24` bytes, row-major and unpadded.
    """
    header_text = format_gap_slate_header(gap.skipped_duration, language)
    range_text = format_gap_slate_range(
        gap.previous_local_time,
        gap.next_local_time,
        language,
    )
    canvas = PIL.Image.new(
        OUTPUT_IMAGE_MODE,
        (target_dimensions.width, target_dimensions.height),
        BACKGROUND_COLOUR,
    )
    available_width = _available_text_width(target_dimensions)
    header = _fit_line(
        header_text,
        _base_pixel_size(HEADER_FONT_RATIO, target_dimensions.short_edge),
        available_width,
    )
    range_line = _fit_line(
        range_text,
        _base_pixel_size(RANGE_FONT_RATIO, target_dimensions.short_edge),
        available_width,
    )
    draw = PIL.ImageDraw.Draw(canvas)
    _draw_centred_block(draw, target_dimensions, header, range_line)
    return canvas.tobytes()


def _base_pixel_size(font_ratio: float, short_edge: int) -> int:
    """Return the spec-scaled font pixel size before any fit-down."""
    return max(MINIMUM_FONT_PIXELS, round(font_ratio * short_edge))


def _available_text_width(target_dimensions: FrameDimensions) -> int:
    """Return the canvas width left for ink after both side margins."""
    side_margin = max(1, round(SIDE_MARGIN_RATIO * target_dimensions.short_edge))
    return max(MINIMUM_TEXT_WIDTH_PIXELS, target_dimensions.width - 2 * side_margin)


def _fit_line(text: str, base_pixel_size: int, available_width: int) -> _LineMetrics:
    """Measure a line at the largest font size at or below the base that fits the width.

    Glyph advances grow with the font size, so a linear descent from the base size
    stops at the first size that fits. A canvas narrower than the one-pixel
    rendering of a line cannot fit it at all; the line then keeps the minimum size
    and is centred, so the frame boundary is the only limit.
    """
    pixel_size = base_pixel_size
    ink_box = _measure_ink_box(text, pixel_size)
    while pixel_size > MINIMUM_FONT_PIXELS and (round(ink_box[2] - ink_box[0]) > available_width):
        pixel_size -= 1
        ink_box = _measure_ink_box(text, pixel_size)
    ink_left, ink_top, ink_right, ink_bottom = ink_box
    return _LineMetrics(
        text=text,
        pixel_size=pixel_size,
        ink_offset_x=round(ink_left),
        ink_offset_y=round(ink_top),
        ink_width=round(ink_right - ink_left),
        ink_height=round(ink_bottom - ink_top),
    )


def _measure_ink_box(text: str, pixel_size: int) -> tuple[float, float, float, float]:
    """Return the font's ink bounding box of a line at the given font pixel size."""
    font = load_monospace_font(pixel_size)
    return font.getbbox(text)


def _draw_centred_block(
    draw: PIL.ImageDraw.ImageDraw,
    target_dimensions: FrameDimensions,
    header: _LineMetrics,
    range_line: _LineMetrics,
) -> None:
    """Draw the header above the range line, both horizontally centred as one block."""
    line_gap = max(
        MINIMUM_LINE_GAP_PIXELS,
        round(LINE_GAP_RATIO * target_dimensions.short_edge),
    )
    block_height = header.ink_height + line_gap + range_line.ink_height
    header_top = (target_dimensions.height - block_height) // 2
    _draw_centred_line(draw, target_dimensions.width, header, header_top)
    _draw_centred_line(
        draw,
        target_dimensions.width,
        range_line,
        header_top + header.ink_height + line_gap,
    )


def _draw_centred_line(
    draw: PIL.ImageDraw.ImageDraw,
    canvas_width: int,
    line: _LineMetrics,
    ink_top: int,
) -> None:
    """Draw one line with its ink box horizontally centred at the given ink top."""
    ink_left = (canvas_width - line.ink_width) // 2
    font = load_monospace_font(line.pixel_size)
    draw.text(
        (ink_left - line.ink_offset_x, ink_top - line.ink_offset_y),
        line.text,
        font=font,
        fill=FOREGROUND_COLOUR,
    )
