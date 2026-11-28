"""Scale 8-bit sRGB frames by a linear-light Exposure Normalization gain."""

import math

import PIL.Image

# IEC 61966-2-1 encodes sRGB as a linear segment near black joined to a power
# segment; 0.04045 is the sRGB code and 0.0031308 the linear light where they meet.
SRGB_TO_LINEAR_THRESHOLD = 0.04045
LINEAR_TO_SRGB_THRESHOLD = 0.0031308
# The black-end segment is the straight line `c / 12.92` in both directions.
LINEAR_SEGMENT_SLOPE = 12.92
# The power segment is `((c + 0.055) / 1.055) ** 2.4` and its inverse
# `1.055 * l ** (1 / 2.4) - 0.055`, so it needs an offset, a gain and an exponent.
POWER_SEGMENT_OFFSET = 0.055
POWER_SEGMENT_SCALE = 1.055
POWER_SEGMENT_EXPONENT = 2.4
# 8-bit channels carry codes 0..255, so one transfer table has 256 entries.
MAXIMUM_8BIT_CODE = 255
# Linear light is clamped into [0.0, 1.0] before re-encoding so gain surplus
# becomes a clean white clip instead of an out-of-range code.
MINIMUM_LINEAR_LIGHT = 0.0
MAXIMUM_LINEAR_LIGHT = 1.0
# ADR-0001: identical camera exposure settings must leave recorded pixels untouched.
IDENTITY_GAIN = 1.0


def convert_srgb_to_linear(srgb_channel: float) -> float:
    """Convert one normalized sRGB channel into linear light.

    Args:
        srgb_channel: sRGB channel value in `[0.0, 1.0]`.

    Returns:
        Linear-light channel value in `[0.0, 1.0]`.
    """
    if srgb_channel <= SRGB_TO_LINEAR_THRESHOLD:
        return srgb_channel / LINEAR_SEGMENT_SLOPE
    # math.pow keeps the result typed as float, where the ** operator widens to Any.
    return math.pow(
        (srgb_channel + POWER_SEGMENT_OFFSET) / POWER_SEGMENT_SCALE, POWER_SEGMENT_EXPONENT
    )


def convert_linear_to_srgb(linear_channel: float) -> float:
    """Convert one linear-light channel into a normalized sRGB value.

    Args:
        linear_channel: Linear-light channel value in `[0.0, 1.0]`.

    Returns:
        sRGB channel value in `[0.0, 1.0]`.
    """
    if linear_channel <= LINEAR_TO_SRGB_THRESHOLD:
        return linear_channel * LINEAR_SEGMENT_SLOPE
    # math.pow keeps the result typed as float, where the ** operator widens to Any.
    return (
        POWER_SEGMENT_SCALE * math.pow(linear_channel, 1.0 / POWER_SEGMENT_EXPONENT)
        - POWER_SEGMENT_OFFSET
    )


def apply_exposure_gain(image: PIL.Image.Image, gain: float) -> PIL.Image.Image:
    """Multiply an 8-bit RGB frame's linear light by one exposure gain.

    The input must already be a `"RGB"` image with 8-bit channels, as Pass 2
    always supplies after decode and orientation; other modes are not converted.

    Args:
        image: 8-bit `"RGB"` Source Image frame to scale.
        gain: Linear-light multiplier; `> 1.0` brightens and `< 1.0` darkens.

    Returns:
        A new 8-bit `"RGB"` image with the same size; the input is not modified.
    """
    if gain == IDENTITY_GAIN:
        return image.copy()
    gain_lut = _build_gain_lut(gain)
    # Pillow wants one 256-entry table per band, so the same table is repeated for
    # every band to keep R, G and B on one identical curve.
    return image.point(gain_lut * len(image.getbands()))


def _build_gain_lut(gain: float) -> list[int]:
    """Return the 256-entry 8-bit sRGB table of one linear-light gain."""
    gain_lut: list[int] = []
    for srgb_code in range(MAXIMUM_8BIT_CODE + 1):
        linear_channel = convert_srgb_to_linear(srgb_code / MAXIMUM_8BIT_CODE)
        boosted_linear_channel = min(
            max(linear_channel * gain, MINIMUM_LINEAR_LIGHT), MAXIMUM_LINEAR_LIGHT
        )
        # Python's `round` breaks an exact .5 code toward the even code, which is
        # the rounding basis of the whole table.
        gain_lut.append(round(convert_linear_to_srgb(boosted_linear_channel) * MAXIMUM_8BIT_CODE))
    return gain_lut
