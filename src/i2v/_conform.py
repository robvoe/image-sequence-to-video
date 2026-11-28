"""Conform Source Image frames to the output canvas without geometric stretching."""

import PIL.Image
import PIL.ImageOps

from ._errors import AspectMismatchError
from ._models import AspectMismatchPolicy, FrameDimensions

# Spec pins the pad fill to opaque #000000, matching the encoder's black background.
BLACK_BAR_COLOUR: tuple[int, int, int] = (0, 0, 0)
# Both Pass 1 ratio grouping and the `fail` policy treat deviations up to 0.5% as
# the same aspect ratio, tolerating camera even-pixel rounding.
ASPECT_RATIO_TOLERANCE = 0.005
# LANCZOS is Pillow's sharpest separable filter for shrinking and enlarging alike;
# pad and crop share it so one scale factor always yields identical pixel geometry.
CONFORM_RESAMPLING_FILTER: PIL.Image.Resampling = PIL.Image.Resampling.LANCZOS
# Video Frames are 8-bit sRGB triples, the pixel format the encoder consumes.
OUTPUT_IMAGE_MODE = "RGB"
# A sub-pixel scaled edge, for example 3 rows shrunk into a 100 px canvas, must
# still be one pixel because `resize` rejects a zero-sized target.
MINIMUM_SCALED_EDGE_PIXELS = 1


def conform_and_resize_frame(
    image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
    mismatch_policy: AspectMismatchPolicy,
    *,
    reference_aspect_ratio: float | None = None,
) -> PIL.Image.Image:
    """Conform one frame to the canvas by padding, cropping, or rejecting a mismatch.

    Args:
        image: The decoded Source Image frame; it is never mutated.
        target_dimensions: The output canvas the frame is conformed to.
        mismatch_policy: `pad` fits the frame inside the canvas on black bars,
            `crop` covers the canvas and centre-crops the excess, and `fail`
            rejects a frame beyond the aspect-ratio tolerance.
        reference_aspect_ratio: The ratio the `fail` policy measures against;
            defaults to the canvas ratio.

    Returns:
        A new `RGB` frame of exactly `target_dimensions`.

    Raises:
        AspectMismatchError: If the frame deviates from the reference ratio by more
            than the tolerance and `mismatch_policy` is `AspectMismatchPolicy.FAIL`.
    """
    resolved_reference_ratio = (
        target_dimensions.aspect_ratio if reference_aspect_ratio is None else reference_aspect_ratio
    )
    if mismatch_policy is AspectMismatchPolicy.PAD:
        # A frame smaller than the canvas is scaled up to fit: the no-upscale rule
        # belongs to Pass 1 dimension planning, not to per-frame conforming.
        return _fit_and_pad(image, target_dimensions)
    if mismatch_policy is AspectMismatchPolicy.CROP:
        return _cover_and_centre_crop(image, target_dimensions)
    _raise_if_beyond_aspect_tolerance(image, resolved_reference_ratio)
    # A ratio inside the tolerance needs no stretch, so `fail` conforms exactly like
    # `pad` and leaves at most a sub-percent sliver of black.
    return _fit_and_pad(image, target_dimensions)


def _fit_and_pad(
    image: PIL.Image.Image,
    target_dimensions: FrameDimensions,
) -> PIL.Image.Image:
    """Scale the frame to fit inside the canvas and centre it on black."""
    scale = min(
        target_dimensions.width / image.width,
        target_dimensions.height / image.height,
    )
    fitted_width = _scale_edge(image.width, scale)
    fitted_height = _scale_edge(image.height, scale)
    fitted_image = _resize_to_rgb(image, (fitted_width, fitted_height))
    canvas = PIL.Image.new(
        OUTPUT_IMAGE_MODE,
        (target_dimensions.width, target_dimensions.height),
        BLACK_BAR_COLOUR,
    )
    canvas.paste(
        fitted_image,
        (
            (target_dimensions.width - fitted_width) // 2,
            (target_dimensions.height - fitted_height) // 2,
        ),
    )
    return canvas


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
    reference_ratio: float,
) -> None:
    """Reject a frame whose ratio deviates from the reference beyond the tolerance."""
    observed_ratio = image.width / image.height
    relative_deviation = abs(observed_ratio - reference_ratio) / reference_ratio
    if relative_deviation > ASPECT_RATIO_TOLERANCE:
        raise AspectMismatchError(
            f"image aspect ratio {observed_ratio:.4f} deviates from the reference aspect ratio "
            f"{reference_ratio:.4f} by more than {ASPECT_RATIO_TOLERANCE:.1%}"
        )
