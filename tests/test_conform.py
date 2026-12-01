"""Verify aspect-ratio conforming, backdrop rendering, and per-frame resizing."""

import PIL.Image
import PIL.ImageFilter
import PIL.ImageOps
import pytest

from i2v import _conform
from i2v._conform import conform_and_resize_frame
from i2v._errors import AspectMismatchError
from i2v._models import AspectMismatchPolicy, FrameDimensions, PadConfig, PadMode


@pytest.mark.parametrize(
    ("source_size", "canvas_size", "mismatch_policy"),
    [
        pytest.param(
            (40, 20), (20, 40), AspectMismatchPolicy.PAD, id="landscape-into-portrait-canvas-pad"
        ),
        pytest.param(
            (40, 20), (20, 40), AspectMismatchPolicy.CROP, id="landscape-into-portrait-canvas-crop"
        ),
        pytest.param(
            (20, 40), (40, 20), AspectMismatchPolicy.PAD, id="portrait-into-landscape-canvas-pad"
        ),
        pytest.param(
            (20, 40), (40, 20), AspectMismatchPolicy.CROP, id="portrait-into-landscape-canvas-crop"
        ),
        pytest.param(
            (30, 30), (40, 20), AspectMismatchPolicy.PAD, id="square-into-landscape-canvas-pad"
        ),
        pytest.param(
            (30, 30), (40, 20), AspectMismatchPolicy.CROP, id="square-into-landscape-canvas-crop"
        ),
        pytest.param((40, 20), (40, 20), AspectMismatchPolicy.PAD, id="matching-ratio-canvas-pad"),
        pytest.param(
            (40, 20), (40, 20), AspectMismatchPolicy.CROP, id="matching-ratio-canvas-crop"
        ),
        pytest.param((1, 1), (8, 4), AspectMismatchPolicy.PAD, id="one-pixel-source-pad"),
        pytest.param((1, 1), (8, 4), AspectMismatchPolicy.CROP, id="one-pixel-source-crop"),
        pytest.param(
            (101, 37), (100, 50), AspectMismatchPolicy.PAD, id="odd-source-into-even-canvas-pad"
        ),
        pytest.param(
            (101, 37), (100, 50), AspectMismatchPolicy.CROP, id="odd-source-into-even-canvas-crop"
        ),
    ],
)
def test_return_canvas_sized_rgb_image_without_mutating_source(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    mismatch_policy: AspectMismatchPolicy,
) -> None:
    source_image = PIL.Image.new("RGB", source_size, (120, 60, 30))
    untouched_image = source_image.copy()
    target_dimensions = FrameDimensions(width=canvas_size[0], height=canvas_size[1])

    result = conform_and_resize_frame(source_image, target_dimensions, mismatch_policy)

    assert result.size == canvas_size
    assert result.mode == "RGB"
    assert result is not source_image
    assert source_image.size == source_size
    assert source_image.mode == "RGB"
    assert source_image.tobytes() == untouched_image.tobytes()


def test_convert_grayscale_source_to_eight_bit_rgb() -> None:
    source_image = PIL.Image.new("L", (20, 10), 200)
    target_dimensions = FrameDimensions(width=10, height=10)

    result = conform_and_resize_frame(source_image, target_dimensions, AspectMismatchPolicy.PAD)

    assert result.mode == "RGB"
    assert result.getpixel((5, 4)) == (200, 200, 200)


@pytest.mark.parametrize(
    ("source_size", "canvas_size", "black_bar_rects", "content_rect"),
    [
        pytest.param(
            (20, 20),
            (40, 20),
            ((0, 0, 10, 20), (30, 0, 40, 20)),
            (10, 0, 30, 20),
            id="square-into-wide-canvas-gets-ten-pixel-side-bars",
        ),
        pytest.param(
            (20, 20),
            (20, 40),
            ((0, 0, 20, 10), (0, 30, 20, 40)),
            (0, 10, 20, 30),
            id="square-into-tall-canvas-gets-ten-pixel-top-and-bottom-bars",
        ),
        pytest.param(
            (20, 10),
            (20, 40),
            ((0, 0, 20, 15), (0, 25, 20, 40)),
            (0, 15, 20, 25),
            id="wide-into-tall-canvas-gets-fifteen-pixel-top-and-bottom-bars",
        ),
    ],
)
def test_pad_color_fill_centred_opaque_black_bars(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    black_bar_rects: tuple[tuple[int, int, int, int], ...],
    content_rect: tuple[int, int, int, int],
) -> None:
    source_image = PIL.Image.new("RGB", source_size, (128, 128, 128))
    target_dimensions = FrameDimensions(width=canvas_size[0], height=canvas_size[1])

    result = conform_and_resize_frame(
        source_image,
        target_dimensions,
        AspectMismatchPolicy.PAD,
        pad_config=PadConfig(mode=PadMode.COLOR, color_rgb=(0, 0, 0)),
    )

    for black_bar_rect in black_bar_rects:
        assert result.crop(black_bar_rect).getextrema() == ((0, 0), (0, 0), (0, 0))
    assert result.crop(content_rect).getextrema() == ((128, 128), (128, 128), (128, 128))


@pytest.mark.parametrize(
    ("source_size", "canvas_size", "bar_rects", "color_rgb"),
    [
        pytest.param(
            (20, 20),
            (40, 20),
            ((0, 0, 10, 20), (30, 0, 40, 20)),
            (17, 34, 51),
            id="custom-colour-side-bars-around-square",
        ),
        pytest.param(
            (20, 20),
            (20, 40),
            ((0, 0, 20, 10), (0, 30, 20, 40)),
            (250, 200, 129),
            id="custom-colour-top-and-bottom-bars",
        ),
    ],
)
def test_pad_color_fill_bars_with_exactly_the_configured_colour(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    bar_rects: tuple[tuple[int, int, int, int], ...],
    color_rgb: tuple[int, int, int],
) -> None:
    source_image = PIL.Image.new("RGB", source_size, (128, 128, 128))
    target_dimensions = FrameDimensions(width=canvas_size[0], height=canvas_size[1])
    red, green, blue = color_rgb

    result = conform_and_resize_frame(
        source_image,
        target_dimensions,
        AspectMismatchPolicy.PAD,
        pad_config=PadConfig(mode=PadMode.COLOR, color_rgb=color_rgb),
    )

    for bar_rect in bar_rects:
        assert result.crop(bar_rect).getextrema() == ((red, red), (green, green), (blue, blue))


def test_pad_blur_backdrop_darkens_a_bright_frame_to_the_overlay_scrim_level() -> None:
    source_image = PIL.Image.new("RGB", (20, 20), (255, 255, 255))
    target_dimensions = FrameDimensions(width=40, height=20)

    result = conform_and_resize_frame(source_image, target_dimensions, AspectMismatchPolicy.PAD)

    assert result.crop((0, 0, 10, 20)).getextrema() == ((95, 95), (95, 95), (95, 95))
    assert result.crop((30, 0, 40, 20)).getextrema() == ((95, 95), (95, 95), (95, 95))
    assert result.crop((10, 0, 30, 20)).getextrema() == ((255, 255), (255, 255), (255, 255))


@pytest.mark.parametrize(
    ("source_size", "canvas_size", "fitted_size", "cover_size", "blur_radius_units"),
    [
        pytest.param((30, 30), (64, 48), (48, 48), (8, 6), 3, id="square-into-landscape-canvas"),
        pytest.param((40, 20), (30, 60), (30, 15), (3, 7), 2, id="landscape-into-tall-canvas"),
        pytest.param(
            (12, 6), (6, 8), (6, 3), (1, 1), 1, id="tiny-canvas-floors-cover-and-blur-radius"
        ),
        # 0.06 * 75 = 4.5 is an exact tie, and Python's `round` resolves half-way ties
        # half-to-even, so this canvas deliberately takes 4 units (0.5 px) rather than 5.
        pytest.param(
            (75, 75),
            (125, 75),
            (75, 75),
            (15, 9),
            4,
            id="blur-radius-tie-rounds-half-to-even-down",
        ),
        # The same tie at 0.06 * 125 = 7.5 rounds half-to-even up to 8 units, which is what
        # separates that deliberate rounding from truncation.
        pytest.param(
            (125, 125),
            (200, 125),
            (125, 125),
            (25, 15),
            8,
            id="blur-radius-tie-rounds-half-to-even-up",
        ),
        # Only the backdrop proxy's height axis floors to one pixel here; the width stays 12.
        pytest.param(
            (7, 7), (100, 7), (7, 7), (12, 1), 1, id="cover-proxy-floors-only-the-height-axis"
        ),
    ],
)
def test_pad_blur_backdrop_matches_an_independently_computed_recipe(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    fitted_size: tuple[int, int],
    cover_size: tuple[int, int],
    blur_radius_units: int,
) -> None:
    source_image = PIL.Image.new("RGB", source_size)
    # One smooth gradient, one modulo fringe, and one two-pixel block checkerboard: a
    # smooth-only source leaves a wrong backdrop recipe only one or two levels away, where
    # a lucky rounding could hide it.
    source_image.putdata(
        [
            (
                x * 255 // (source_size[0] - 1),
                (x * 7 + y * 13) % 256,
                255 if (x // 2 + y // 2) % 2 else 24,
            )
            for y in range(source_size[1])
            for x in range(source_size[0])
        ]
    )
    target_dimensions = FrameDimensions(width=canvas_size[0], height=canvas_size[1])

    result = conform_and_resize_frame(source_image, target_dimensions, AspectMismatchPolicy.PAD)

    fitted_image = source_image.resize(fitted_size, PIL.Image.Resampling.LANCZOS)
    cover_image = PIL.ImageOps.fit(
        fitted_image,
        cover_size,
        method=PIL.Image.Resampling.BILINEAR,
        centering=(0.5, 0.5),
    )
    blurred_cover = cover_image.filter(PIL.ImageFilter.GaussianBlur(radius=blur_radius_units / 8))
    darkened_cover = blurred_cover.point(
        [round(channel_value * 95 / 255) for channel_value in range(256)] * 3
    )
    expected_image = darkened_cover.resize(canvas_size, PIL.Image.Resampling.BILINEAR)
    expected_image.paste(
        fitted_image,
        ((canvas_size[0] - fitted_size[0]) // 2, (canvas_size[1] - fitted_size[1]) // 2),
    )

    assert result.tobytes() == expected_image.tobytes()


@pytest.mark.parametrize(
    ("mismatch_policy", "pad_config"),
    [
        pytest.param(
            AspectMismatchPolicy.PAD,
            PadConfig(),
            id="default-blur-backdrop",
        ),
        pytest.param(
            AspectMismatchPolicy.PAD,
            PadConfig(mode=PadMode.COLOR, color_rgb=(12, 34, 56)),
            id="custom-colour-backdrop",
        ),
        pytest.param(
            AspectMismatchPolicy.FAIL,
            PadConfig(mode=PadMode.BLUR, color_rgb=(12, 34, 56)),
            id="fail-policy",
        ),
    ],
)
def test_full_canvas_frame_never_constructs_a_backdrop(
    monkeypatch: pytest.MonkeyPatch,
    mismatch_policy: AspectMismatchPolicy,
    pad_config: PadConfig,
) -> None:
    def reject_backdrop_construction(*_args: object, **_kwargs: object) -> PIL.Image.Image:
        raise AssertionError("a frame that fills the canvas needs no backdrop")

    monkeypatch.setattr(_conform, "_build_blurred_backdrop", reject_backdrop_construction)
    monkeypatch.setattr(_conform, "_solid_canvas", reject_backdrop_construction)
    source_image = PIL.Image.new("RGB", (200, 100), (40, 80, 120))
    target_dimensions = FrameDimensions(width=200, height=100)

    result = conform_and_resize_frame(
        source_image,
        target_dimensions,
        mismatch_policy,
        pad_config=pad_config,
    )

    assert (
        result.tobytes() == source_image.resize((200, 100), PIL.Image.Resampling.LANCZOS).tobytes()
    )


def test_crop_keep_centre_quadrants_and_drop_outer_bands() -> None:
    source_image = PIL.Image.new("RGB", (80, 40), (255, 0, 255))
    source_image.paste((255, 0, 0), (10, 0, 40, 20))
    source_image.paste((0, 255, 0), (40, 0, 70, 20))
    source_image.paste((0, 0, 255), (10, 20, 40, 40))
    source_image.paste((255, 255, 255), (40, 20, 70, 40))
    source_image.paste((255, 255, 0), (70, 0, 80, 40))
    target_dimensions = FrameDimensions(width=20, height=20)

    result = conform_and_resize_frame(source_image, target_dimensions, AspectMismatchPolicy.CROP)

    assert result.size == (20, 20)
    assert result.getpixel((0, 0)) == (255, 0, 0)
    assert result.getpixel((19, 0)) == (0, 255, 0)
    assert result.getpixel((0, 19)) == (0, 0, 255)
    assert result.getpixel((19, 19)) == (255, 255, 255)
    observed_colours = {colour for _, colour in result.getcolors(maxcolors=4096) or ()}
    assert (255, 0, 255) not in observed_colours
    assert (255, 255, 0) not in observed_colours


@pytest.mark.parametrize(
    ("source_size", "canvas_size"),
    [
        pytest.param((4000, 30), (1920, 1080), id="panorama-into-1080p"),
        pytest.param((30, 4000), (1080, 1920), id="tower-into-portrait-1080p"),
        pytest.param((80, 40), (20, 20), id="small-landscape-into-square"),
    ],
)
def test_crop_match_single_pass_image_ops_fit(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
) -> None:
    source_image = PIL.Image.new("RGB", source_size, (70, 110, 150))
    target_dimensions = FrameDimensions(width=canvas_size[0], height=canvas_size[1])

    result = conform_and_resize_frame(source_image, target_dimensions, AspectMismatchPolicy.CROP)
    expected_image = PIL.ImageOps.fit(
        PIL.Image.new("RGB", source_size, (70, 110, 150)),
        canvas_size,
        method=PIL.Image.Resampling.LANCZOS,
        centering=(0.5, 0.5),
    )

    assert result.size == canvas_size
    assert result.tobytes() == expected_image.tobytes()


def test_crop_keep_centre_window_of_patterned_source() -> None:
    source_image = PIL.Image.new("RGB", (100, 40), (255, 0, 0))
    source_image.paste((0, 255, 0), (30, 0, 70, 40))
    source_image.paste((0, 0, 255), (70, 0, 100, 40))
    target_dimensions = FrameDimensions(width=60, height=40)

    result = conform_and_resize_frame(source_image, target_dimensions, AspectMismatchPolicy.CROP)

    assert result.size == (60, 40)
    assert result.getpixel((0, 20)) == (255, 0, 0)
    assert result.getpixel((9, 20)) == (255, 0, 0)
    assert result.getpixel((10, 20)) == (0, 255, 0)
    assert result.getpixel((49, 20)) == (0, 255, 0)
    assert result.getpixel((50, 20)) == (0, 0, 255)
    assert result.getpixel((59, 20)) == (0, 0, 255)


@pytest.mark.parametrize(
    ("mismatch_policy", "marker_window", "expected_marker_bbox", "marker_interior_rect"),
    [
        pytest.param(
            AspectMismatchPolicy.PAD,
            (20, 25, 58, 66),
            (10, 10, 30, 30),
            (35, 40, 45, 50),
            id="pad-keeps-square-marker-square",
        ),
        pytest.param(
            AspectMismatchPolicy.CROP,
            (0, 10, 60, 70),
            (10, 10, 50, 50),
            (20, 30, 40, 50),
            id="crop-keeps-square-marker-square",
        ),
    ],
)
def test_conform_never_stretches_a_square_marker(
    mismatch_policy: AspectMismatchPolicy,
    marker_window: tuple[int, int, int, int],
    expected_marker_bbox: tuple[int, int, int, int],
    marker_interior_rect: tuple[int, int, int, int],
) -> None:
    source_image = PIL.Image.new("RGB", (200, 100), (0, 0, 0))
    source_image.paste((255, 255, 255), (60, 20, 100, 60))
    source_image.paste((255, 255, 255), (120, 10, 121, 90))
    target_dimensions = FrameDimensions(width=100, height=100)

    result = conform_and_resize_frame(source_image, target_dimensions, mismatch_policy)

    marker_mask = (
        result.crop(marker_window).convert("L").point(lambda value: 255 if value >= 200 else 0)
    )
    assert marker_mask.getbbox() == expected_marker_bbox
    assert result.crop(marker_interior_rect).getextrema() == (
        (255, 255),
        (255, 255),
        (255, 255),
    )


@pytest.mark.parametrize(
    ("mismatch_policy", "line_window"),
    [
        pytest.param(AspectMismatchPolicy.PAD, (52, 20, 70, 80), id="pad-keeps-line-vertical"),
        pytest.param(AspectMismatchPolicy.CROP, (62, 0, 80, 100), id="crop-keeps-line-vertical"),
    ],
)
def test_conform_never_tilts_a_vertical_line(
    mismatch_policy: AspectMismatchPolicy,
    line_window: tuple[int, int, int, int],
) -> None:
    source_image = PIL.Image.new("RGB", (200, 100), (0, 0, 0))
    source_image.paste((255, 255, 255), (60, 20, 100, 60))
    source_image.paste((255, 255, 255), (120, 10, 121, 90))
    target_dimensions = FrameDimensions(width=100, height=100)

    result = conform_and_resize_frame(source_image, target_dimensions, mismatch_policy)

    line_mask = (
        result.crop(line_window).convert("L").point(lambda value: 255 if value >= 100 else 0)
    )
    line_bbox = line_mask.getbbox()
    assert line_bbox is not None
    line_width = line_bbox[2] - line_bbox[0]
    line_height = line_bbox[3] - line_bbox[1]
    assert line_width <= 3
    assert line_height >= 30


@pytest.mark.parametrize(
    "source_size",
    [
        pytest.param((200, 100), id="exact-target-ratio"),
        pytest.param((499, 250), id="ratio-two-tenths-of-a-percent-off"),
        pytest.param((249, 125), id="ratio-within-half-a-percent"),
    ],
)
def test_fail_within_tolerance_conforms_like_solid_black_color_pad(
    source_size: tuple[int, int],
) -> None:
    source_image = PIL.Image.new("RGB", source_size, (90, 140, 200))
    target_dimensions = FrameDimensions(width=200, height=100)

    fail_result = conform_and_resize_frame(
        source_image, target_dimensions, AspectMismatchPolicy.FAIL
    )
    black_pad_result = conform_and_resize_frame(
        source_image,
        target_dimensions,
        AspectMismatchPolicy.PAD,
        pad_config=PadConfig(mode=PadMode.COLOR, color_rgb=(0, 0, 0)),
    )

    assert fail_result.tobytes() == black_pad_result.tobytes()


@pytest.mark.parametrize(
    ("source_size", "canvas_size", "fitted_size", "reference_aspect_ratio"),
    [
        pytest.param(
            (201, 300),
            (200, 300),
            (200, 299),
            None,
            id="exactly-half-a-percent-wider-than-canvas-ratio",
        ),
        pytest.param(
            (3015, 300),
            (3000, 300),
            (3000, 299),
            None,
            id="exactly-half-a-percent-wider-than-ten-to-one-canvas-ratio",
        ),
        pytest.param(
            (201, 300),
            (200, 300),
            (200, 299),
            200 / 300,
            id="exactly-half-a-percent-wider-than-explicit-reference-ratio",
        ),
        pytest.param(
            (3015, 300),
            (3000, 300),
            (3000, 299),
            3000 / 300,
            id="exactly-half-a-percent-wider-than-explicit-ten-to-one-ratio",
        ),
    ],
)
def test_fail_accepts_the_exact_half_percent_boundary_and_ignores_pad_config(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    fitted_size: tuple[int, int],
    reference_aspect_ratio: float | None,
) -> None:
    source_image = PIL.Image.new("RGB", source_size, (240, 180, 60))
    target_dimensions = FrameDimensions(width=canvas_size[0], height=canvas_size[1])
    bar_rect = (0, canvas_size[1] - 1, canvas_size[0], canvas_size[1])

    result = conform_and_resize_frame(
        source_image,
        target_dimensions,
        AspectMismatchPolicy.FAIL,
        pad_config=PadConfig(mode=PadMode.BLUR, color_rgb=(0, 60, 120)),
        reference_aspect_ratio=reference_aspect_ratio,
    )

    expected_image = PIL.Image.new("RGB", canvas_size, (0, 0, 0))
    expected_image.paste(
        PIL.Image.new("RGB", fitted_size, (240, 180, 60)),
        ((canvas_size[0] - fitted_size[0]) // 2, (canvas_size[1] - fitted_size[1]) // 2),
    )
    assert result.size == canvas_size
    assert result.tobytes() == expected_image.tobytes()
    assert result.crop(bar_rect).getextrema() == ((0, 0), (0, 0), (0, 0))


@pytest.mark.parametrize(
    ("source_size", "canvas_size", "observed_pattern", "reference_pattern"),
    [
        pytest.param(
            (200, 100),
            (100, 100),
            r"2\.0000",
            r"1\.0000",
            id="landscape-source-into-square-canvas",
        ),
        pytest.param(
            (100, 200),
            (200, 100),
            r"0\.5000",
            r"2\.0000",
            id="portrait-source-into-landscape-canvas",
        ),
        pytest.param(
            (198, 100),
            (200, 100),
            r"1\.9800",
            r"2\.0000",
            id="one-percent-deviation-into-two-to-one-canvas",
        ),
        pytest.param(
            (993, 500),
            (200, 100),
            r"1\.9860",
            r"2\.0000",
            id="point-seven-percent-deviation-into-two-to-one-canvas",
        ),
        pytest.param(
            (202, 300),
            (200, 300),
            r"0\.6733",
            r"0\.6667",
            id="just-beyond-half-a-percent-of-two-to-three-canvas",
        ),
        pytest.param(
            (3016, 300),
            (3000, 300),
            r"10\.0533",
            r"10\.0000",
            id="just-beyond-half-a-percent-of-ten-to-one-canvas",
        ),
    ],
)
def test_fail_reject_comparing_observed_and_reference_ratio(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    observed_pattern: str,
    reference_pattern: str,
) -> None:
    source_image = PIL.Image.new("RGB", source_size, (10, 20, 30))
    target_dimensions = FrameDimensions(width=canvas_size[0], height=canvas_size[1])

    with pytest.raises(
        AspectMismatchError,
        match=(
            rf"^image aspect ratio {observed_pattern} deviates from the reference aspect ratio "
            rf"{reference_pattern} by more than 0\.5%"
        ),
    ):
        conform_and_resize_frame(source_image, target_dimensions, AspectMismatchPolicy.FAIL)


@pytest.mark.parametrize(
    ("source_size", "canvas_size", "observed_pattern", "reference_pattern"),
    [
        pytest.param(
            (202, 300),
            (200, 300),
            r"0\.6733",
            r"0\.6667",
            id="just-beyond-half-a-percent-of-explicit-two-to-three-ratio",
        ),
        pytest.param(
            (3016, 300),
            (3000, 300),
            r"10\.0533",
            r"10\.0000",
            id="just-beyond-half-a-percent-of-explicit-ten-to-one-ratio",
        ),
    ],
)
def test_fail_reject_just_beyond_tolerance_against_an_explicit_reference_ratio(
    source_size: tuple[int, int],
    canvas_size: tuple[int, int],
    observed_pattern: str,
    reference_pattern: str,
) -> None:
    source_image = PIL.Image.new("RGB", source_size, (10, 20, 30))
    target_dimensions = FrameDimensions(width=canvas_size[0], height=canvas_size[1])
    reference_aspect_ratio = target_dimensions.aspect_ratio

    with pytest.raises(
        AspectMismatchError,
        match=(
            rf"^image aspect ratio {observed_pattern} deviates from the reference aspect ratio "
            rf"{reference_pattern} by more than 0\.5%"
        ),
    ):
        conform_and_resize_frame(
            source_image,
            target_dimensions,
            AspectMismatchPolicy.FAIL,
            reference_aspect_ratio=reference_aspect_ratio,
        )


def test_fail_accept_source_matching_reference_despite_canvas_ratio() -> None:
    source_image = PIL.Image.new("RGB", (500, 500), (200, 120, 40))
    target_dimensions = FrameDimensions(width=1280, height=720)

    result = conform_and_resize_frame(
        source_image,
        target_dimensions,
        AspectMismatchPolicy.FAIL,
        reference_aspect_ratio=1.0,
    )
    black_pad_result = conform_and_resize_frame(
        source_image,
        target_dimensions,
        AspectMismatchPolicy.PAD,
        pad_config=PadConfig(mode=PadMode.COLOR, color_rgb=(0, 0, 0)),
    )

    assert result.size == (1280, 720)
    assert result.mode == "RGB"
    assert result.tobytes() == black_pad_result.tobytes()


def test_fail_reject_source_matching_canvas_but_not_reference() -> None:
    source_image = PIL.Image.new("RGB", (1280, 720), (200, 120, 40))
    target_dimensions = FrameDimensions(width=1280, height=720)

    with pytest.raises(
        AspectMismatchError,
        match=(
            r"^image aspect ratio 1\.7778 deviates from the reference aspect ratio "
            r"1\.0000 by more than 0\.5%$"
        ),
    ):
        conform_and_resize_frame(
            source_image,
            target_dimensions,
            AspectMismatchPolicy.FAIL,
            reference_aspect_ratio=1.0,
        )


@pytest.mark.parametrize(
    "mismatch_policy",
    [
        pytest.param(AspectMismatchPolicy.PAD, id="very-wide-source-pad"),
        pytest.param(AspectMismatchPolicy.CROP, id="very-wide-source-crop"),
    ],
)
def test_conform_very_wide_source_without_zero_edge(
    mismatch_policy: AspectMismatchPolicy,
) -> None:
    source_image = PIL.Image.new("RGB", (1000, 3), (60, 90, 120))
    target_dimensions = FrameDimensions(width=100, height=100)

    result = conform_and_resize_frame(source_image, target_dimensions, mismatch_policy)

    assert result.size == (100, 100)
    assert result.mode == "RGB"


@pytest.mark.parametrize(
    "mismatch_policy",
    [
        pytest.param(AspectMismatchPolicy.PAD, id="tiny-canvas-pad"),
        pytest.param(AspectMismatchPolicy.CROP, id="tiny-canvas-crop"),
    ],
)
def test_conform_one_pixel_source_into_tiny_canvas(
    mismatch_policy: AspectMismatchPolicy,
) -> None:
    source_image = PIL.Image.new("RGB", (1, 1), (0, 255, 0))
    target_dimensions = FrameDimensions(width=5, height=5)

    result = conform_and_resize_frame(source_image, target_dimensions, mismatch_policy)

    assert result.size == (5, 5)
    assert result.mode == "RGB"
    assert result.getpixel((2, 2)) == (0, 255, 0)
