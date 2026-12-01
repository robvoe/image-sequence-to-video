"""Render the localized Timestamp Overlay and the Day-Progress Dial onto Video Frames."""

import dataclasses
import datetime

import PIL.Image
import PIL.ImageDraw

from ._fonts import load_monospace_font
from ._localization import format_localized_timestamp
from ._models import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    SECONDS_PER_MINUTE,
    FrameDimensions,
    OverlayConfig,
    OverlayCorner,
    OverlayPlacement,
)

# Video Frames are 8-bit sRGB triples, the pixel format the encoder consumes.
OUTPUT_IMAGE_MODE = "RGB"
# A fully transparent layer pixel leaves the frame untouched where no overlay ink
# lands, so compositing one RGBA layer keeps the frame in `OUTPUT_IMAGE_MODE`.
TRANSPARENT_COLOUR: tuple[int, int, int, int] = (0, 0, 0, 0)
# 63% opaque black dims any scene far enough for white text to stay legible while
# still showing the frame underneath as a backdrop instead of an opaque box.
PILL_FILL_COLOUR: tuple[int, int, int, int] = (0, 0, 0, 160)
# Pure white is the brightest ink a dark pill can carry, so the caption stays the
# most legible element of the overlay at any frame brightness.
PILL_TEXT_COLOUR: tuple[int, int, int, int] = (255, 255, 255, 255)
# A cool light blue keeps the ring visible on dark night frames and stays the one
# hue no greyscale detail of the pill or of the antialiased text can produce.
DIAL_RING_COLOUR: tuple[int, int, int, int] = (170, 210, 255, 255)
# Amber is the natural daylight hue and stays distinct from the cool ring and from
# every greyscale pill or text pixel, so the filled part reads at a glance.
DIAL_PIE_COLOUR: tuple[int, int, int, int] = (255, 196, 64, 255)

# Spec §4.4 pins both base sizes as fractions of the canvas short edge.
TIMESTAMP_HEIGHT_RATIO = 0.035
DIAL_DIAMETER_RATIO = 0.06
# 2% of the short edge is a tight but visible screen-edge gap at any resolution.
CORNER_MARGIN_RATIO = 0.02
# 0.8% of the short edge reads as pill padding rather than a letterbox.
PILL_PADDING_RATIO = 0.008
# 1.2% of the short edge rounds the pill corners without turning it into a capsule.
PILL_CORNER_RADIUS_RATIO = 0.012
# 1.2% of the short edge separates the timestamp text from the dial in one pill.
CONTENT_GAP_RATIO = 0.012
# 12% of the outer diameter is thick enough to read as an outline next to the pie.
DIAL_RING_WIDTH_RATIO = 0.12

# FreeType needs at least one pixel of em size; anything smaller cannot render.
MINIMUM_FONT_PIXELS = 1
# A one-pixel-wide dial leaves no interior for a pie, so the dial spans two pixels.
MINIMUM_DIAL_DIAMETER_PIXELS = 2
# A zero-width outline would vanish against the filled pie it surrounds.
MINIMUM_RING_WIDTH_PIXELS = 1
# Padding, corner radius, content gap and screen margin all floor at one pixel so
# Pillow never receives a zero extent for an element the overlay has to draw.
MINIMUM_OVERLAY_PIXELS = 1
# Pillow measures angles from 3 o'clock clockwise, so -90 degrees is 12 o'clock
# and an increasing angle sweeps clockwise through the day.
PIE_START_ANGLE_DEGREES = -90.0
# A full turn closes the sector back onto 12 o'clock; the capture day stops one
# second short of it, so a drawn pie never quite becomes a disc.
PIE_FULL_TURN_DEGREES = 360.0
# Midnight has no elapsed time, so the dial shows its empty ring and no sector.
EMPTY_DAY_FRACTION = 0.0


@dataclasses.dataclass(frozen=True, slots=True)
class _TextMetrics:
    """Measure the ink box one rendered timestamp string occupies."""

    pixel_size: int
    offset_x: int
    offset_y: int
    width: int
    height: int


def compute_day_progress_fraction(capture_local_time: datetime.datetime) -> float:
    """Return the elapsed fraction of the capture day from whole clock seconds.

    Args:
        capture_local_time: The naive camera wall-clock capture time.

    Returns:
        The fraction of the day elapsed, from `0.0` at midnight to just under
        `1.0` at the last second of the day.
    """
    elapsed_seconds = (
        capture_local_time.hour * SECONDS_PER_HOUR
        + capture_local_time.minute * SECONDS_PER_MINUTE
        + capture_local_time.second
    )
    return elapsed_seconds / SECONDS_PER_DAY


def apply_frame_overlays(
    image: PIL.Image.Image,
    capture_local_time: datetime.datetime,
    overlay_config: OverlayConfig,
) -> PIL.Image.Image:
    """Draw the enabled overlay pills onto a copy of one Video Frame.

    Args:
        image: The frame to annotate; it is never mutated.
        capture_local_time: The frame's naive camera wall-clock capture time.
        overlay_config: Localization language and both overlay placements.

    Returns:
        A new frame of the same size, in the overlay-free copy when both overlays
        are disabled and otherwise in `OUTPUT_IMAGE_MODE` with the pills composited.
    """
    if not overlay_config.timestamp.enabled and not overlay_config.day_dial.enabled:
        return image.copy()
    canvas = image.convert(OUTPUT_IMAGE_MODE)
    overlay_layer = PIL.Image.new("RGBA", canvas.size, TRANSPARENT_COLOUR)
    draw = PIL.ImageDraw.Draw(overlay_layer)
    dimensions = FrameDimensions(width=canvas.width, height=canvas.height)
    day_progress_fraction = compute_day_progress_fraction(capture_local_time)
    if _share_a_corner(overlay_config):
        _draw_same_corner_pill(
            draw,
            dimensions,
            overlay_config,
            capture_local_time,
            day_progress_fraction,
        )
    else:
        if overlay_config.timestamp.enabled:
            timestamp_text = format_localized_timestamp(
                capture_local_time,
                overlay_config.language,
            )
            _draw_timestamp_pill(draw, dimensions, overlay_config.timestamp, timestamp_text)
        if overlay_config.day_dial.enabled:
            _draw_dial_pill(draw, dimensions, overlay_config.day_dial, day_progress_fraction)
    composited = PIL.Image.alpha_composite(canvas.convert("RGBA"), overlay_layer)
    return composited.convert(OUTPUT_IMAGE_MODE)


def _share_a_corner(overlay_config: OverlayConfig) -> bool:
    """Return whether both enabled overlays are anchored in the same corner."""
    return (
        overlay_config.timestamp.enabled
        and overlay_config.day_dial.enabled
        and overlay_config.timestamp.position is overlay_config.day_dial.position
    )


def _draw_timestamp_pill(
    draw: PIL.ImageDraw.ImageDraw,
    dimensions: FrameDimensions,
    placement: OverlayPlacement,
    text: str,
) -> None:
    """Draw the timestamp text inside its own semi-transparent pill."""
    pixel_size = _timestamp_pixel_size(placement, dimensions.short_edge)
    metrics = _measure_timestamp_text(text, pixel_size)
    padding = _scaled_pixels(PILL_PADDING_RATIO, dimensions.short_edge)
    pill_size = (metrics.width + 2 * padding, metrics.height + 2 * padding)
    pill_box = _place_pill(placement.position, pill_size, dimensions)
    _draw_pill(draw, pill_box, dimensions.short_edge)
    _draw_timestamp_text(
        draw,
        text,
        metrics,
        (pill_box[0] + padding, pill_box[1] + padding),
    )


def _draw_dial_pill(
    draw: PIL.ImageDraw.ImageDraw,
    dimensions: FrameDimensions,
    placement: OverlayPlacement,
    day_progress_fraction: float,
) -> None:
    """Draw the Day-Progress Dial inside its own semi-transparent pill."""
    diameter = _dial_diameter(placement, dimensions.short_edge)
    padding = _scaled_pixels(PILL_PADDING_RATIO, dimensions.short_edge)
    pill_side = diameter + 2 * padding
    pill_box = _place_pill(placement.position, (pill_side, pill_side), dimensions)
    _draw_pill(draw, pill_box, dimensions.short_edge)
    dial_left = pill_box[0] + padding
    dial_top = pill_box[1] + padding
    _draw_day_dial(
        draw,
        (dial_left, dial_top, dial_left + diameter - 1, dial_top + diameter - 1),
        day_progress_fraction,
    )


def _draw_same_corner_pill(
    draw: PIL.ImageDraw.ImageDraw,
    dimensions: FrameDimensions,
    overlay_config: OverlayConfig,
    capture_local_time: datetime.datetime,
    day_progress_fraction: float,
) -> None:
    """Draw both overlays side by side inside one shared semi-transparent pill."""
    timestamp_text = format_localized_timestamp(capture_local_time, overlay_config.language)
    pixel_size = _timestamp_pixel_size(overlay_config.timestamp, dimensions.short_edge)
    metrics = _measure_timestamp_text(timestamp_text, pixel_size)
    diameter = _dial_diameter(overlay_config.day_dial, dimensions.short_edge)
    padding = _scaled_pixels(PILL_PADDING_RATIO, dimensions.short_edge)
    gap = _scaled_pixels(CONTENT_GAP_RATIO, dimensions.short_edge)
    content_height = max(metrics.height, diameter)
    pill_size = (2 * padding + metrics.width + gap + diameter, content_height + 2 * padding)
    pill_box = _place_pill(overlay_config.timestamp.position, pill_size, dimensions)
    _draw_pill(draw, pill_box, dimensions.short_edge)
    _draw_timestamp_text(
        draw,
        timestamp_text,
        metrics,
        (
            pill_box[0] + padding,
            pill_box[1] + padding + (content_height - metrics.height) // 2,
        ),
    )
    dial_left = pill_box[0] + padding + metrics.width + gap
    dial_top = pill_box[1] + padding + (content_height - diameter) // 2
    _draw_day_dial(
        draw,
        (dial_left, dial_top, dial_left + diameter - 1, dial_top + diameter - 1),
        day_progress_fraction,
    )


def _timestamp_pixel_size(placement: OverlayPlacement, short_edge: int) -> int:
    """Return the timestamp font pixel size."""
    return max(
        MINIMUM_FONT_PIXELS,
        round(placement.scale * TIMESTAMP_HEIGHT_RATIO * short_edge),
    )


def _measure_timestamp_text(text: str, pixel_size: int) -> _TextMetrics:
    """Measure the ink box of the timestamp string at the given font pixel size."""
    font = load_monospace_font(pixel_size)
    left, top, right, bottom = font.getbbox(text)
    ink_left = round(left)
    ink_top = round(top)
    ink_right = round(right)
    ink_bottom = round(bottom)
    return _TextMetrics(
        pixel_size=pixel_size,
        offset_x=ink_left,
        offset_y=ink_top,
        width=ink_right - ink_left,
        height=ink_bottom - ink_top,
    )


def _draw_timestamp_text(
    draw: PIL.ImageDraw.ImageDraw,
    text: str,
    metrics: _TextMetrics,
    origin: tuple[int, int],
) -> None:
    """Draw the timestamp string with its ink box top-left at origin."""
    font = load_monospace_font(metrics.pixel_size)
    ink_origin = (origin[0] - metrics.offset_x, origin[1] - metrics.offset_y)
    draw.text(ink_origin, text, font=font, fill=PILL_TEXT_COLOUR)


def _dial_diameter(placement: OverlayPlacement, short_edge: int) -> int:
    """Return the dial's outer diameter in pixels."""
    return max(
        MINIMUM_DIAL_DIAMETER_PIXELS,
        round(placement.scale * DIAL_DIAMETER_RATIO * short_edge),
    )


def _draw_day_dial(
    draw: PIL.ImageDraw.ImageDraw,
    dial_box: tuple[int, int, int, int],
    day_progress_fraction: float,
) -> None:
    """Draw the ring outline and its clockwise-from-12-o'clock progress pie."""
    diameter = dial_box[2] - dial_box[0] + 1
    ring_width = max(MINIMUM_RING_WIDTH_PIXELS, round(DIAL_RING_WIDTH_RATIO * diameter))
    draw.ellipse(dial_box, outline=DIAL_RING_COLOUR, width=ring_width)
    if day_progress_fraction <= EMPTY_DAY_FRACTION:
        # Pillow normalises an end angle at or before the start angle into a full
        # turn, so an empty day must skip the pie call instead of drawing a disc.
        return
    end_angle = PIE_START_ANGLE_DEGREES + PIE_FULL_TURN_DEGREES * day_progress_fraction
    draw.pieslice(
        _inset_box(dial_box, ring_width),
        start=PIE_START_ANGLE_DEGREES,
        end=end_angle,
        fill=DIAL_PIE_COLOUR,
    )


def _draw_pill(
    draw: PIL.ImageDraw.ImageDraw,
    pill_box: tuple[int, int, int, int],
    short_edge: int,
) -> None:
    """Draw the semi-transparent rounded pill background."""
    radius = _scaled_pixels(PILL_CORNER_RADIUS_RATIO, short_edge)
    draw.rounded_rectangle(pill_box, radius=radius, fill=PILL_FILL_COLOUR)


def _place_pill(
    corner: OverlayCorner,
    pill_size: tuple[int, int],
    dimensions: FrameDimensions,
) -> tuple[int, int, int, int]:
    """Return the pill box anchored in the given corner and clamped into the canvas."""
    margin = _scaled_pixels(CORNER_MARGIN_RATIO, dimensions.short_edge)
    canvas_width = dimensions.width
    canvas_height = dimensions.height
    pill_width, pill_height = pill_size
    is_right_corner = corner in (OverlayCorner.TOP_RIGHT, OverlayCorner.BOTTOM_RIGHT)
    is_bottom_corner = corner in (OverlayCorner.BOTTOM_LEFT, OverlayCorner.BOTTOM_RIGHT)
    anchor_x = canvas_width - margin - pill_width if is_right_corner else margin
    anchor_y = canvas_height - margin - pill_height if is_bottom_corner else margin
    # Squeeze the screen-edge margin to zero before clipping content; a canvas
    # smaller than the pill can only clip at its far edge.
    left_x = max(0, min(anchor_x, canvas_width - pill_width))
    top_y = max(0, min(anchor_y, canvas_height - pill_height))
    return (left_x, top_y, left_x + pill_width - 1, top_y + pill_height - 1)


def _inset_box(
    box: tuple[int, int, int, int],
    inset: int,
) -> tuple[int, int, int, int]:
    """Shrink a pixel box by inset on every side, keeping it non-empty."""
    inset_box = (box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset)
    if inset_box[0] > inset_box[2] or inset_box[1] > inset_box[3]:
        # A dial only a few pixels wide has no room for a ring and an inner pie,
        # so the pie fills the whole slot rather than vanishing.
        return box
    return inset_box


def _scaled_pixels(ratio: float, short_edge: int) -> int:
    """Return a short-edge-derived pixel count of at least one pixel."""
    return max(MINIMUM_OVERLAY_PIXELS, round(ratio * short_edge))
