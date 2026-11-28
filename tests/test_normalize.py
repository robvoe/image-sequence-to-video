"""Verify the piecewise sRGB transfer function and the linear-light gain stage.

Boundary rule observed in IEC 61966-2-1 and pinned below: the linear segment is
inclusive (`code <= 0.04045` and `linear <= 0.0031308`), and only a value strictly
above those thresholds takes the power segment.
"""

import PIL.Image
import pytest

from i2v._normalize import (
    _build_gain_lut,
    apply_exposure_gain,
    convert_linear_to_srgb,
    convert_srgb_to_linear,
)


@pytest.mark.parametrize(
    ("srgb_channel", "expected_linear_channel"),
    [
        pytest.param(0.0, 0.0, id="black"),
        pytest.param(0.0031308, 0.00024232198142414861, id="inverse-threshold-code"),
        pytest.param(0.00392156862745098, 0.0003035269835488375, id="darkest-nonzero-code"),
        pytest.param(0.04045, 0.0031308049535603713, id="linear-segment-upper-bound"),
        pytest.param(0.04046, 0.003131594552688991, id="first-power-segment-code"),
        pytest.param(0.5, 0.21404114048223255, id="mid-grey"),
        pytest.param(0.75, 0.5225215539683921, id="light-grey"),
        pytest.param(0.99, 0.9774019338064516, id="just-below-white"),
        pytest.param(1.0, 1.0, id="white"),
    ],
)
def test_convert_srgb_to_linear_matches_iec_piecewise_curve(
    srgb_channel: float, expected_linear_channel: float
) -> None:
    linear_channel = convert_srgb_to_linear(srgb_channel)

    assert linear_channel == pytest.approx(expected_linear_channel, abs=1e-15)


@pytest.mark.parametrize(
    ("linear_channel", "expected_srgb_channel"),
    [
        pytest.param(0.0, 0.0, id="black"),
        pytest.param(0.0003035269835488375, 0.00392156862745098, id="darkest-nonzero-code"),
        pytest.param(0.0031308, 0.040449936, id="linear-segment-upper-bound"),
        pytest.param(0.0031309, 0.04045117777859802, id="first-power-segment-code"),
        pytest.param(0.04045, 0.222205501683302, id="inverse-threshold-as-linear-value"),
        pytest.param(0.21404114048223255, 0.5, id="mid-grey"),
        pytest.param(0.5225215539683921, 0.75, id="light-grey"),
        pytest.param(0.9774019338064516, 0.9899999999999999, id="just-below-white"),
        pytest.param(1.0, 0.9999999999999999, id="white"),
    ],
)
def test_convert_linear_to_srgb_matches_iec_piecewise_curve(
    linear_channel: float, expected_srgb_channel: float
) -> None:
    srgb_channel = convert_linear_to_srgb(linear_channel)

    assert srgb_channel == pytest.approx(expected_srgb_channel, abs=1e-15)


def test_piecewise_threshold_uses_the_linear_segment_inclusively() -> None:
    assert convert_srgb_to_linear(0.04045) == pytest.approx(0.0031308049535603713, abs=1e-15)
    assert convert_srgb_to_linear(0.04046) == pytest.approx(0.003131594552688991, abs=1e-15)
    assert convert_linear_to_srgb(0.0031308) == pytest.approx(0.040449936, abs=1e-15)
    assert convert_linear_to_srgb(0.0031309) == pytest.approx(0.04045117777859802, abs=1e-15)


@pytest.mark.parametrize(
    "srgb_channel",
    [
        pytest.param(0.0, id="black"),
        pytest.param(0.001, id="linear-segment"),
        pytest.param(0.0031308, id="linear-segment-upper-bound"),
        pytest.param(0.0031309, id="first-power-segment-code"),
        pytest.param(0.02, id="dark-power-segment"),
        pytest.param(0.04045, id="sRGB-linear-upper-bound"),
        pytest.param(0.04046, id="just-above-sRGB-linear-upper-bound"),
        pytest.param(0.5, id="mid-grey"),
        pytest.param(0.75, id="light-grey"),
        pytest.param(0.99, id="just-below-white"),
        pytest.param(1.0, id="white"),
    ],
)
def test_transfer_function_round_trips_every_sample(srgb_channel: float) -> None:
    # The 0.04045 boundary maps to 0.0031308049..., just above the inverse
    # threshold, so its round trip lands 3e-8 low; every other sample is exact
    # within one float ulp.
    round_tripped_channel = convert_linear_to_srgb(convert_srgb_to_linear(srgb_channel))

    assert round_tripped_channel == pytest.approx(srgb_channel, abs=1e-7)


def test_identity_gain_returns_bit_identical_copy() -> None:
    source_bytes = bytes(
        [value for code in range(256) for value in (code, 255 - code, (code * 7) % 256)]
    )
    source = PIL.Image.frombytes("RGB", (256, 1), source_bytes)

    output = apply_exposure_gain(source, 1.0)

    assert output.tobytes() == source_bytes
    assert source.tobytes() == source_bytes
    assert output is not source


@pytest.mark.parametrize(
    ("gain", "expected_minimum_code", "expected_maximum_code"),
    [
        pytest.param(0.0625, 0, 71, id="night-gain-table-range"),
        pytest.param(1.0, 0, 255, id="identity-table-range"),
        pytest.param(16.0, 0, 255, id="sixteenfold-gain-table-range"),
    ],
)
def test_lookup_table_stays_within_the_8bit_range(
    gain: float, expected_minimum_code: int, expected_maximum_code: int
) -> None:
    gain_lut = _build_gain_lut(gain)

    assert len(gain_lut) == 256
    assert min(gain_lut) == expected_minimum_code
    assert max(gain_lut) == expected_maximum_code


def test_gain_lut_matches_full_float_evaluation_for_every_8bit_code() -> None:
    source = PIL.Image.frombytes(
        "RGB",
        (256, 1),
        bytes([value for code in range(256) for value in (code, 255 - code, (code * 7) % 256)]),
    )

    output = apply_exposure_gain(source, 2.0)

    expected_bytes = bytearray()
    for code in range(256):
        for srgb_code in (code, 255 - code, (code * 7) % 256):
            srgb_channel = srgb_code / 255.0
            linear_channel = (
                srgb_channel / 12.92
                if srgb_channel <= 0.04045
                else ((srgb_channel + 0.055) / 1.055) ** 2.4
            )
            boosted_linear_channel = min(max(linear_channel * 2.0, 0.0), 1.0)
            boosted_srgb_channel = (
                boosted_linear_channel * 12.92
                if boosted_linear_channel <= 0.0031308
                else 1.055 * boosted_linear_channel ** (1 / 2.4) - 0.055
            )
            expected_bytes.append(round(boosted_srgb_channel * 255.0))
    assert output.tobytes() == bytes(expected_bytes)


def test_identity_gain_bypasses_the_lookup_table(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_on_lookup_table_build(gain: float) -> list[int]:
        raise AssertionError(f"identity gain must not build a lookup table, received {gain}")

    monkeypatch.setattr("i2v._normalize._build_gain_lut", fail_on_lookup_table_build)
    source = PIL.Image.new("RGB", (2, 1), (12, 200, 77))

    output = apply_exposure_gain(source, 1.0)

    assert output.tobytes() == bytes((12, 200, 77, 12, 200, 77))


@pytest.mark.parametrize(
    (
        "source_pixel",
        "gain",
        "expected_pixel",
        "expected_red_green_ratio",
        "expected_green_blue_ratio",
    ),
    [
        pytest.param(
            (200, 150, 100),
            1.5,
            (239, 180, 121),
            1.8937851306736682,
            2.393227128956546,
            id="warm-midtone-brightened",
        ),
        pytest.param(
            (96, 64, 32),
            2.0,
            (133, 90, 47),
            2.2814882674424912,
            3.5495716935008232,
            id="warm-shadow-doubled",
        ),
    ],
)
def test_gain_preserves_linear_channel_ratios_of_unclipped_pixels(
    source_pixel: tuple[int, int, int],
    gain: float,
    expected_pixel: tuple[int, int, int],
    expected_red_green_ratio: float,
    expected_green_blue_ratio: float,
) -> None:
    source = PIL.Image.new("RGB", (1, 1), source_pixel)

    output = apply_exposure_gain(source, gain)

    assert output.tobytes() == bytes(expected_pixel)
    red_byte, green_byte, blue_byte = output.tobytes()
    red_green_ratio = convert_srgb_to_linear(red_byte / 255.0) / convert_srgb_to_linear(
        green_byte / 255.0
    )
    green_blue_ratio = convert_srgb_to_linear(green_byte / 255.0) / convert_srgb_to_linear(
        blue_byte / 255.0
    )
    assert red_green_ratio == pytest.approx(expected_red_green_ratio, rel=0.02)
    assert green_blue_ratio == pytest.approx(expected_green_blue_ratio, rel=0.02)


@pytest.mark.parametrize(
    ("source_pixel", "gain", "expected_pixel"),
    [
        pytest.param((250, 250, 250), 16.0, (255, 255, 255), id="highlight-clamps-to-white"),
        pytest.param((200, 150, 100), 16.0, (255, 255, 255), id="no-wraparound-under-16x-gain"),
        pytest.param((1, 2, 3), 16.0, (15, 25, 32), id="blackest-pixel-lifts-without-wraparound"),
        pytest.param((64, 64, 64), 0.0625, (11, 11, 11), id="night-darkening-stays-above-black"),
        pytest.param((255, 255, 255), 0.0625, (71, 71, 71), id="white-under-night-gain"),
        pytest.param((10, 40, 200), 0.0625, (1, 4, 53), id="cool-pixel-under-night-gain"),
    ],
)
def test_extreme_gains_clamp_without_wraparound(
    source_pixel: tuple[int, int, int], gain: float, expected_pixel: tuple[int, int, int]
) -> None:
    source = PIL.Image.new("RGB", (1, 1), source_pixel)

    output = apply_exposure_gain(source, gain)

    assert output.tobytes() == bytes(expected_pixel)


def test_mid_grey_brightens_monotonically_across_gains() -> None:
    source = PIL.Image.new("RGB", (1, 1), (128, 128, 128))

    output_pixels = [
        apply_exposure_gain(source, gain).tobytes() for gain in (0.25, 0.5, 1.0, 2.0, 4.0)
    ]

    assert output_pixels == [
        bytes((66, 66, 66)),
        bytes((92, 92, 92)),
        bytes((128, 128, 128)),
        bytes((176, 176, 176)),
        bytes((239, 239, 239)),
    ]
    assert output_pixels == sorted(output_pixels)


def test_gain_returns_new_rgb_image_without_mutating_input() -> None:
    source = PIL.Image.new("RGB", (3, 2), (90, 120, 150))
    source_bytes = source.tobytes()

    output = apply_exposure_gain(source, 2.0)

    assert output.mode == "RGB"
    assert output.size == (3, 2)
    assert output is not source
    assert source.tobytes() == source_bytes
    assert output.tobytes() == bytes([125, 165, 205] * 6)
