"""Conform Source Image frames to the output canvas without geometric stretching."""

import PIL.Image
import PIL.ImageFilter
import PIL.ImageOps

from ._errors import AspectMismatchError
from ._models import (
    ASPECT_RATIO_TOLERANCE,
    COLOUR_CHANNEL_COUNT,
    MAXIMUM_COLOUR_CHANNEL_VALUE,
    AspectMismatchPolicy,
    FrameDimensions,
    PadConfig,
    PadMode,
    are_dimensions_within_aspect_tolerance,
    is_dimensions_within_ratio_tolerance,
)

# `fail` fills a sub-tolerance sliver with opaque #000000 so a rejected-ratio policy never
# exposes the configured `pad` backdrop; `pad` itself defaults to the blurred backdrop.
BLACK_BAR_COLOUR: tuple[int, int, int] = (0, 0, 0)
# Conforming runs once per Video Frame, so one shared frozen backdrop config carries the
# `blur` default without re-allocating it on every call.
DEFAULT_PAD_CONFIG = PadConfig()
# LANCZOS is Pillow's sharpest separable filter for shrinking and enlarging alike; every
# proportional scale shares it so one scale factor always yields identical pixel geometry.
CONFORM_RESAMPLING_FILTER: PIL.Image.Resampling = PIL.Image.Resampling.LANCZOS
# The backdrop is downscaled to a small proxy and upsampled again, so bilinear is the
# cheapest filter whose detail the heavy Gaussian blur would erase anyway.
BACKDROP_RESAMPLING_FILTER: PIL.Image.Resampling = PIL.Image.Resampling.BILINEAR
# Video Frames are 8-bit sRGB triples, the pixel format the encoder consumes.
OUTPUT_IMAGE_MODE = "RGB"
# One sRGB channel spans 8 bits, so a single 256-entry table covers every channel value.
SRGB_CHANNEL_VALUE_COUNT = MAXIMUM_COLOUR_CHANNEL_VALUE + 1
# A sub-pixel scaled edge, for example 3 rows shrunk into a 100 px canvas, must still be
# one pixel because `resize` rejects a zero-sized target.
MINIMUM_SCALED_EDGE_PIXELS = 1
# Covering at one eighth of each edge puts the backdrop proxy at 1/64 of the canvas pixels;
# the lost detail would vanish under the Gaussian blur regardless.
BACKDROP_PROXY_EDGE_DIVISOR = 8
# The blur radius is `max(1, round(0.06 * short_edge)) / 8` pixels: the factor scales the
# glow with the canvas, the eighth-pixel unit keeps it soft on the proxy, and the floor of
# one unit stops a tiny canvas from blurring to a hard-edged backdrop.
BACKDROP_BLUR_RADIUS_FACTOR = 0.06
MINIMUM_BACKDROP_BLUR_RADIUS_UNITS = 1
BACKDROP_BLUR_RADIUS_DIVISOR = 8
# Darkening every channel by 95/255 matches the light a (0, 0, 0, 160) overlay pill scrim
# passes through, so the backdrop sits at the same darkness as the Timestamp Overlay.
BACKDROP_DARKEN_SCALE = 95
BACKDROP_DARKEN_CHANNEL_LUT: tuple[int, ...] = tuple(
    round(channel_value * BACKDROP_DARKEN_SCALE / MAXIMUM_COLOUR_CHANNEL_VALUE)
    for channel_value in range(SRGB_CHANNEL_VALUE_COUNT)
)
# `Image.point` maps one flat table per band, so the single-channel table repeats once for
# each of the three sRGB bands.
BACKDROP_DARKEN_PIXEL_LUT = BACKDROP_DARKEN_CHANNEL_LUT * COLOUR_CHANNEL_COUNT


def conform_and_resize_frame(
    image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
    mismatch_policy: AspectMismatchPolicy,
    *,
    pad_config: PadConfig = DEFAULT_PAD_CONFIG,
    reference_aspect_ratio: float | None = None,
) -> PIL.Image.Image:
    """Conform one frame to the canvas by padding, cropping, or rejecting a mismatch.

    Args:
        image: The decoded Source Image frame; it is never mutated.
        target_dimensions: The output canvas the frame is conformed to.
        mismatch_policy: `pad` fits the frame inside the canvas over the configured
            backdrop, `crop` covers the canvas and centre-crops the excess, and `fail`
            rejects a frame beyond the aspect-ratio tolerance.
        pad_config: The backdrop fill style and sRGB colour `pad` pads with; `fail`
            ignores it and always pads onto opaque black.
        reference_aspect_ratio: The ratio the `fail` policy measures against; defaults to
            the canvas ratio.

    Returns:
        A new `RGB` frame of exactly `target_dimensions`.

    Raises:
        AspectMismatchError: If the frame deviates from the reference ratio by more than
            the tolerance and `mismatch_policy` is `AspectMismatchPolicy.FAIL`.
    """
    if mismatch_policy is AspectMismatchPolicy.CROP:
        return _cover_and_centre_crop(image, target_dimensions)
    if mismatch_policy is AspectMismatchPolicy.FAIL:
        # Rejecting before scaling keeps a full-canvas frame from bypassing the check.
        _raise_if_beyond_aspect_tolerance(image, target_dimensions, reference_aspect_ratio)
    fitted_image, fitted_size = _fit_foreground(image, target_dimensions)
    if fitted_size == (target_dimensions.width, target_dimensions.height):
        # A frame that already fills the canvas needs no backdrop at all.
        return fitted_image
    if mismatch_policy is AspectMismatchPolicy.FAIL:
        # A sub-tolerance sliver stays opaque black so `fail` never exposes the configured
        # backdrop.
        return _centre_on_solid_colour(fitted_image, target_dimensions, BLACK_BAR_COLOUR)
    return _centre_on_backdrop(fitted_image, target_dimensions, pad_config)


def _fit_foreground(
    image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
) -> tuple[PIL.Image.Image, tuple[int, int]]:
    """Scale the frame proportionally to fit inside the canvas.

    Args:
        image: The Source Image frame to scale.
        target_dimensions: The canvas the frame is fitted into.

    Returns:
        The scaled `RGB` frame and its pixel size.
    """
    # A frame smaller than the canvas is scaled up to fit: the no-upscale rule belongs to
    # Pass 1 dimension planning, not to per-frame conforming.
    scale = min(
        target_dimensions.width / image.width,
        target_dimensions.height / image.height,
    )
    fitted_size = (_scale_edge(image.width, scale), _scale_edge(image.height, scale))
    return _resize_to_rgb(image, fitted_size), fitted_size


def _centre_on_backdrop(
    fitted_image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
    pad_config: PadConfig,
) -> PIL.Image.Image:
    """Composite the fitted frame onto the configured backdrop."""
    if pad_config.mode is PadMode.COLOR:
        return _centre_on_solid_colour(fitted_image, target_dimensions, pad_config.color_rgb)
    # `PadMode` declares exactly `color` and `blur`, so the blurred backdrop is the one
    # style left; a third style must be added here explicitly rather than fall through.
    return _centre_on_blurred_backdrop(fitted_image, target_dimensions)


def _centre_on_blurred_backdrop(
    fitted_image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
) -> PIL.Image.Image:
    """Composite the fitted frame onto a blurred, darkened copy of the fitted frame."""
    backdrop = _build_blurred_backdrop(fitted_image, target_dimensions)
    return _paste_centred(fitted_image, backdrop)


def _centre_on_solid_colour(
    fitted_image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
    colour: tuple[int, int, int],
) -> PIL.Image.Image:
    """Composite the fitted frame onto an opaque solid-colour canvas."""
    canvas = _solid_canvas(target_dimensions, colour)
    return _paste_centred(fitted_image, canvas)


def _solid_canvas(
    target_dimensions: FrameDimensions,
    colour: tuple[int, int, int],
) -> PIL.Image.Image:
    """Create an opaque canvas of the canvas size filled with one sRGB colour."""
    return PIL.Image.new(
        OUTPUT_IMAGE_MODE,
        (target_dimensions.width, target_dimensions.height),
        colour,
    )


def _paste_centred(
    fitted_image: PIL.Image.Image,
    canvas: PIL.Image.Image,
) -> PIL.Image.Image:
    """Paste the fitted frame centred into the canvas and return the canvas."""
    canvas.paste(
        fitted_image,
        (
            (canvas.width - fitted_image.width) // 2,
            (canvas.height - fitted_image.height) // 2,
        ),
    )
    return canvas


def _build_blurred_backdrop(
    fitted_image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
) -> PIL.Image.Image:
    """Build the blurred, darkened, cover-scaled backdrop of the fitted frame.

    Args:
        fitted_image: The sharp foreground the backdrop is derived from.
        target_dimensions: The canvas the backdrop fills.

    Returns:
        A new `RGB` backdrop of exactly `target_dimensions`.
    """
    proxy_size = (
        max(1, target_dimensions.width // BACKDROP_PROXY_EDGE_DIVISOR),
        max(1, target_dimensions.height // BACKDROP_PROXY_EDGE_DIVISOR),
    )
    # ImageOps.fit samples the covered source crop in one resize pass instead of
    # materialising the whole covered image at canvas resolution.
    cover_image = PIL.ImageOps.fit(
        fitted_image,
        proxy_size,
        method=BACKDROP_RESAMPLING_FILTER,
        centering=(0.5, 0.5),
    )
    blurred_cover = cover_image.filter(
        PIL.ImageFilter.GaussianBlur(radius=_backdrop_blur_radius(target_dimensions))
    )
    darkened_cover = blurred_cover.point(BACKDROP_DARKEN_PIXEL_LUT)
    return darkened_cover.resize(
        (target_dimensions.width, target_dimensions.height),
        BACKDROP_RESAMPLING_FILTER,
    )


def _backdrop_blur_radius(target_dimensions: FrameDimensions) -> float:
    """Return the backdrop Gaussian blur radius in pixels for one canvas."""
    radius_units = max(
        MINIMUM_BACKDROP_BLUR_RADIUS_UNITS,
        round(BACKDROP_BLUR_RADIUS_FACTOR * target_dimensions.short_edge),
    )
    return radius_units / BACKDROP_BLUR_RADIUS_DIVISOR


def _cover_and_centre_crop(
    image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
) -> PIL.Image.Image:
    """Scale the frame to cover the canvas and cut the excess edges symmetrically."""
    # ImageOps.fit samples the covered source crop in one resize pass instead of
    # materialising the whole covered image, so an extreme ratio such as a 4000 px wide
    # panorama on a 1080p canvas stays within the O(1) frame-memory contract.
    return PIL.ImageOps.fit(
        image.convert(OUTPUT_IMAGE_MODE),
        (target_dimensions.width, target_dimensions.height),
        method=CONFORM_RESAMPLING_FILTER,
        centering=(0.5, 0.5),
    )


def _scale_edge(pixel_count: int, scale: float) -> int:
    """Return one proportionally scaled canvas edge of at least one pixel."""
    return max(MINIMUM_SCALED_EDGE_PIXELS, round(pixel_count * scale))


def _resize_to_rgb(
    image: PIL.Image.Image,
    size: tuple[int, int],
) -> PIL.Image.Image:
    """Return an 8-bit RGB copy of the frame scaled to the given size."""
    return image.convert(OUTPUT_IMAGE_MODE).resize(size, CONFORM_RESAMPLING_FILTER)


def _raise_if_beyond_aspect_tolerance(
    image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
    reference_aspect_ratio: float | None,
) -> None:
    """Reject a frame whose ratio deviates from the reference beyond the tolerance."""
    source_dimensions = FrameDimensions(width=image.width, height=image.height)
    if reference_aspect_ratio is None:
        within_tolerance = are_dimensions_within_aspect_tolerance(
            source_dimensions,
            target_dimensions,
        )
        resolved_reference_ratio = target_dimensions.aspect_ratio
    else:
        within_tolerance = is_dimensions_within_ratio_tolerance(
            source_dimensions,
            reference_aspect_ratio,
        )
        resolved_reference_ratio = reference_aspect_ratio
    if within_tolerance:
        return
    # The message reports float ratios for the operator while the decision above stays on
    # exact integer cross-products and rationals.
    raise AspectMismatchError(
        f"image aspect ratio {source_dimensions.aspect_ratio:.4f} deviates from the reference "
        f"aspect ratio {resolved_reference_ratio:.4f} by more than {ASPECT_RATIO_TOLERANCE:.1%}"
    )
