"""Verify the localized Timestamp Overlay and the Day-Progress Dial rendering."""

import datetime

import numpy
import PIL.Image
import pytest

import i2v._overlays
from i2v._models import Language, OverlayConfig, OverlayCorner, OverlayPlacement
from i2v._overlays import apply_frame_overlays, compute_day_progress_fraction

PILL_TEXT_RGB: tuple[int, int, int] = (255, 255, 255)
DIAL_RING_RGB: tuple[int, int, int] = (170, 210, 255)
DIAL_PIE_RGB: tuple[int, int, int] = (255, 196, 64)
MID_GREY_RGB: tuple[int, int, int] = (128, 128, 128)


def _changed_mask(
    frame: PIL.Image.Image,
    result: PIL.Image.Image,
) -> numpy.typing.NDArray[numpy.bool_]:
    """Return the pixels the overlays changed relative to the source frame."""
    changed: numpy.typing.NDArray[numpy.bool_] = (
        numpy.asarray(result) != numpy.asarray(frame)
    ).any(axis=2)
    return changed


def _bbox(mask: numpy.typing.NDArray[numpy.bool_]) -> tuple[int, int, int, int]:
    """Return the exclusive pixel box enclosing every set pixel of a mask."""
    rows, columns = numpy.nonzero(mask)
    return (
        int(columns.min()),
        int(rows.min()),
        int(columns.max()) + 1,
        int(rows.max()) + 1,
    )


def _colour_mask(
    pixels: numpy.typing.NDArray[numpy.uint8],
    colour: tuple[int, int, int],
) -> numpy.typing.NDArray[numpy.bool_]:
    """Return the pixels that carry exactly one RGB colour."""
    mask: numpy.typing.NDArray[numpy.bool_] = (pixels == colour).all(axis=2)
    return mask


def _connected_component_sizes(mask: numpy.typing.NDArray[numpy.bool_]) -> list[int]:
    """Return the pixel sizes of the 4-connected regions of a mask, largest first."""
    seen = numpy.zeros_like(mask, dtype=bool)
    sizes: list[int] = []
    for start_row, start_column in zip(*numpy.nonzero(mask), strict=True):
        if seen[start_row, start_column]:
            continue
        seen[start_row, start_column] = True
        pending = [(int(start_row), int(start_column))]
        size = 0
        while pending:
            row, column = pending.pop()
            size += 1
            for next_row, next_column in (
                (row - 1, column),
                (row + 1, column),
                (row, column - 1),
                (row, column + 1),
            ):
                is_inside = 0 <= next_row < mask.shape[0] and 0 <= next_column < mask.shape[1]
                if is_inside and mask[next_row, next_column] and not seen[next_row, next_column]:
                    seen[next_row, next_column] = True
                    pending.append((next_row, next_column))
        sizes.append(size)
    sizes.sort(reverse=True)
    return sizes


@pytest.mark.parametrize(
    ("capture_local_time", "expected_fraction"),
    [
        pytest.param(
            datetime.datetime(2026, 11, 28, 0, 0, 0),
            0.0,
            id="midnight-is-empty",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 6, 0, 0),
            0.25,
            id="six-o-clock-is-one-quarter",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 12, 0, 0),
            0.5,
            id="noon-is-half-a-day",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 18, 0, 0),
            0.75,
            id="six-pm-is-three-quarters",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 23, 59, 59),
            86399 / 86400,
            id="last-second-is-almost-full",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 12, 0, 0, 999999),
            0.5,
            id="noon-microseconds-ignored",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 23, 59, 59, 999999),
            86399 / 86400,
            id="last-second-microseconds-ignored",
        ),
    ],
)
def test_compute_day_progress_fraction(
    capture_local_time: datetime.datetime,
    expected_fraction: float,
) -> None:
    assert compute_day_progress_fraction(capture_local_time) == expected_fraction


@pytest.mark.parametrize(
    ("overlay_config", "frame_size", "frame_colour"),
    [
        pytest.param(
            OverlayConfig(
                language=Language.EN,
                timestamp=OverlayPlacement(
                    enabled=False,
                    position=OverlayCorner.BOTTOM_LEFT,
                    scale=1.0,
                ),
                day_dial=OverlayPlacement(
                    enabled=False,
                    position=OverlayCorner.BOTTOM_RIGHT,
                    scale=1.0,
                ),
            ),
            (64, 48),
            (200, 90, 30),
            id="both-disabled-english-default-corners",
        ),
        pytest.param(
            OverlayConfig(
                language=Language.DE,
                timestamp=OverlayPlacement(
                    enabled=False,
                    position=OverlayCorner.TOP_LEFT,
                    scale=2.0,
                ),
                day_dial=OverlayPlacement(
                    enabled=False,
                    position=OverlayCorner.TOP_RIGHT,
                    scale=0.5,
                ),
            ),
            (33, 17),
            (5, 255, 60),
            id="both-disabled-german-swapped-corners",
        ),
    ],
)
def test_return_byte_identical_copy_when_both_overlays_disabled(
    overlay_config: OverlayConfig,
    frame_size: tuple[int, int],
    frame_colour: tuple[int, int, int],
) -> None:
    frame = PIL.Image.new("RGB", frame_size, frame_colour)

    result = apply_frame_overlays(frame, datetime.datetime(2026, 11, 28, 14, 30), overlay_config)

    assert result is not frame
    assert result.size == frame_size
    assert result.mode == "RGB"
    assert result.tobytes() == frame.tobytes()


def test_skip_overlay_work_when_both_overlays_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_overlay_work_runs(*arguments: object, **keyword_arguments: object) -> None:
        raise AssertionError("disabled overlays must not be laid out")

    monkeypatch.setattr(i2v._overlays, "format_localized_timestamp", fail_if_overlay_work_runs)
    monkeypatch.setattr(i2v._overlays, "_draw_timestamp_pill", fail_if_overlay_work_runs)
    monkeypatch.setattr(i2v._overlays, "_draw_dial_pill", fail_if_overlay_work_runs)
    monkeypatch.setattr(i2v._overlays, "_place_pill", fail_if_overlay_work_runs)
    monkeypatch.setattr(i2v._overlays, "_draw_pill", fail_if_overlay_work_runs)
    monkeypatch.setattr(i2v._overlays, "_draw_day_dial", fail_if_overlay_work_runs)
    frame = PIL.Image.new("RGB", (64, 48), (200, 90, 30))
    overlay_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=False, position=OverlayCorner.TOP_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=False, position=OverlayCorner.TOP_RIGHT, scale=2.0),
    )

    result = apply_frame_overlays(frame, datetime.datetime(2026, 11, 28, 14, 30), overlay_config)

    assert result is not frame
    assert result.size == (64, 48)
    assert result.mode == "RGB"
    assert result.tobytes() == frame.tobytes()


@pytest.mark.parametrize(
    ("timestamp_corner", "corner_region"),
    [
        pytest.param(OverlayCorner.TOP_LEFT, (0, 0, 320, 240), id="top-left"),
        pytest.param(OverlayCorner.TOP_RIGHT, (320, 0, 640, 480), id="top-right"),
        pytest.param(OverlayCorner.BOTTOM_LEFT, (0, 240, 320, 480), id="bottom-left"),
        pytest.param(OverlayCorner.BOTTOM_RIGHT, (320, 240, 640, 480), id="bottom-right"),
    ],
)
def test_draw_timestamp_pill_with_light_text_in_requested_corner(
    timestamp_corner: OverlayCorner,
    corner_region: tuple[int, int, int, int],
) -> None:
    frame = PIL.Image.new("RGB", (640, 480), (240, 240, 240))
    untouched_frame = frame.copy()
    overlay_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=True, position=timestamp_corner, scale=1.0),
        day_dial=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )

    result = apply_frame_overlays(frame, datetime.datetime(2026, 11, 28, 14, 30), overlay_config)

    result_pixels = numpy.asarray(result)
    changed_pixels = _changed_mask(frame, result)

    assert result.size == (640, 480)
    assert result.mode == "RGB"
    assert frame.tobytes() == untouched_frame.tobytes()
    pill_bbox = _bbox(changed_pixels)
    assert corner_region[0] <= pill_bbox[0]
    assert corner_region[1] <= pill_bbox[1]
    assert pill_bbox[2] <= corner_region[2]
    assert pill_bbox[3] <= corner_region[3]
    left_corner = timestamp_corner in (OverlayCorner.TOP_LEFT, OverlayCorner.BOTTOM_LEFT)
    top_corner = timestamp_corner in (OverlayCorner.TOP_LEFT, OverlayCorner.TOP_RIGHT)
    horizontal_gap = pill_bbox[0] if left_corner else 640 - pill_bbox[2]
    vertical_gap = pill_bbox[1] if top_corner else 480 - pill_bbox[3]
    assert horizontal_gap == 10
    assert vertical_gap == 10
    pill_pixels = result_pixels[pill_bbox[1] : pill_bbox[3], pill_bbox[0] : pill_bbox[2]]
    assert pill_pixels.min() < 150
    white_glyph_pixels = int(_colour_mask(pill_pixels, PILL_TEXT_RGB).sum())
    assert white_glyph_pixels > 0


@pytest.mark.parametrize(
    ("dial_corner", "corner_region"),
    [
        pytest.param(OverlayCorner.TOP_LEFT, (0, 0, 320, 240), id="top-left"),
        pytest.param(OverlayCorner.TOP_RIGHT, (320, 0, 640, 480), id="top-right"),
        pytest.param(OverlayCorner.BOTTOM_LEFT, (0, 240, 320, 480), id="bottom-left"),
        pytest.param(OverlayCorner.BOTTOM_RIGHT, (320, 240, 640, 480), id="bottom-right"),
    ],
)
def test_draw_day_dial_pill_in_requested_corner(
    dial_corner: OverlayCorner,
    corner_region: tuple[int, int, int, int],
) -> None:
    frame = PIL.Image.new("RGB", (640, 480), (240, 240, 240))
    untouched_frame = frame.copy()
    overlay_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=dial_corner, scale=1.0),
    )

    result = apply_frame_overlays(frame, datetime.datetime(2026, 11, 28, 14, 30), overlay_config)

    result_pixels = numpy.asarray(result)
    changed_pixels = _changed_mask(frame, result)

    assert result.size == (640, 480)
    assert result.mode == "RGB"
    assert frame.tobytes() == untouched_frame.tobytes()
    pill_bbox = _bbox(changed_pixels)
    assert corner_region[0] <= pill_bbox[0]
    assert corner_region[1] <= pill_bbox[1]
    assert pill_bbox[2] <= corner_region[2]
    assert pill_bbox[3] <= corner_region[3]
    left_corner = dial_corner in (OverlayCorner.TOP_LEFT, OverlayCorner.BOTTOM_LEFT)
    top_corner = dial_corner in (OverlayCorner.TOP_LEFT, OverlayCorner.TOP_RIGHT)
    horizontal_gap = pill_bbox[0] if left_corner else 640 - pill_bbox[2]
    vertical_gap = pill_bbox[1] if top_corner else 480 - pill_bbox[3]
    assert horizontal_gap == 10
    assert vertical_gap == 10
    pill_pixels = result_pixels[pill_bbox[1] : pill_bbox[3], pill_bbox[0] : pill_bbox[2]]
    ring_pixels = int(_colour_mask(pill_pixels, DIAL_RING_RGB).sum())
    pie_pixels = int(_colour_mask(pill_pixels, DIAL_PIE_RGB).sum())
    assert ring_pixels > 0
    assert pie_pixels > 0


@pytest.mark.parametrize(
    (
        "capture_local_time",
        "upper_right_ink",
        "lower_right_ink",
        "lower_left_ink",
        "upper_left_ink",
    ),
    [
        pytest.param(
            datetime.datetime(2026, 11, 28, 0, 0, 0),
            False,
            False,
            False,
            False,
            id="midnight-empty-dial",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 6, 0, 0),
            True,
            False,
            False,
            False,
            id="quarter-fill-reaches-three-o-clock",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 12, 0, 0),
            True,
            True,
            False,
            False,
            id="half-fill-reaches-six-o-clock-through-the-right-half",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 18, 0, 0),
            True,
            True,
            True,
            False,
            id="three-quarter-fill-reaches-nine-o-clock",
        ),
        pytest.param(
            datetime.datetime(2026, 11, 28, 23, 59, 59),
            True,
            True,
            True,
            True,
            id="last-second-fills-every-quadrant",
        ),
    ],
)
def test_fill_day_dial_clockwise_from_twelve(
    capture_local_time: datetime.datetime,
    upper_right_ink: bool,
    lower_right_ink: bool,
    lower_left_ink: bool,
    upper_left_ink: bool,
) -> None:
    frame = PIL.Image.new("RGB", (640, 480), (240, 240, 240))
    overlay_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )

    result = apply_frame_overlays(frame, capture_local_time, overlay_config)

    result_pixels = numpy.asarray(result)
    pill_bbox = _bbox(_changed_mask(frame, result))
    centre_x = (pill_bbox[0] + pill_bbox[2]) // 2
    centre_y = (pill_bbox[1] + pill_bbox[3]) // 2
    # The quadrant windows stop two pixels short of both centre lines, so the
    # sector's own 12-o'clock and 3-o'clock boundary rays never decide a count.
    quadrant_windows = (
        (centre_x + 2, pill_bbox[1] + 2, pill_bbox[2], centre_y - 2),
        (centre_x + 2, centre_y + 2, pill_bbox[2], pill_bbox[3]),
        (pill_bbox[0] + 2, centre_y + 2, centre_x - 2, pill_bbox[3]),
        (pill_bbox[0] + 2, pill_bbox[1] + 2, centre_x - 2, centre_y - 2),
    )
    quadrant_pixels = [
        result_pixels[window[1] : window[3], window[0] : window[2]] for window in quadrant_windows
    ]
    pie_ink = [
        bool(_colour_mask(window_pixels, DIAL_PIE_RGB).any()) for window_pixels in quadrant_pixels
    ]
    ring_ink = [
        bool(_colour_mask(window_pixels, DIAL_RING_RGB).any()) for window_pixels in quadrant_pixels
    ]

    assert pie_ink == [upper_right_ink, lower_right_ink, lower_left_ink, upper_left_ink]
    assert ring_ink == [True, True, True, True]


@pytest.mark.parametrize(
    ("capture_local_time", "expected_pie_pixel_count"),
    [
        pytest.param(datetime.datetime(2026, 11, 28, 0, 0, 0), 0, id="0.000-midnight"),
        pytest.param(datetime.datetime(2026, 11, 28, 3, 0, 0), 62, id="0.125-three-o-clock"),
        pytest.param(datetime.datetime(2026, 11, 28, 6, 0, 0), 115, id="0.250-six-o-clock"),
        pytest.param(datetime.datetime(2026, 11, 28, 9, 0, 0), 165, id="0.375-nine-o-clock"),
        pytest.param(datetime.datetime(2026, 11, 28, 12, 0, 0), 218, id="0.500-noon"),
        pytest.param(datetime.datetime(2026, 11, 28, 15, 0, 0), 268, id="0.625-three-pm"),
        pytest.param(datetime.datetime(2026, 11, 28, 18, 0, 0), 321, id="0.750-six-pm"),
        pytest.param(datetime.datetime(2026, 11, 28, 21, 0, 0), 371, id="0.875-nine-pm"),
        # The last representable second of the day caps the reachable fraction at
        # 86399/86400, which renders the same 413 pie pixels as an exact full turn.
        pytest.param(
            datetime.datetime(2026, 11, 28, 23, 59, 59, 999999),
            413,
            id="1.000-full-turn-at-the-last-second",
        ),
    ],
)
def test_fill_exact_pie_pixel_count_per_day_fraction(
    capture_local_time: datetime.datetime,
    expected_pie_pixel_count: int,
) -> None:
    frame = PIL.Image.new("RGB", (640, 480), (240, 240, 240))
    overlay_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )

    result = apply_frame_overlays(frame, capture_local_time, overlay_config)

    result_pixels = numpy.asarray(result)
    dial_bbox = _bbox(_colour_mask(result_pixels, DIAL_RING_RGB))
    pie_pixels = _colour_mask(result_pixels, DIAL_PIE_RGB)

    # A 640x480 canvas puts round(0.06 * 480) = 29 px of outer diameter in the corner.
    assert dial_bbox == (597, 437, 626, 466)
    assert int(pie_pixels[dial_bbox[1] : dial_bbox[3], dial_bbox[0] : dial_bbox[2]].sum()) == (
        expected_pie_pixel_count
    )


def test_grow_timestamp_pill_with_scale_multiplier() -> None:
    frame = PIL.Image.new("RGB", (640, 480), (240, 240, 240))
    small_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=True, position=OverlayCorner.TOP_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )
    large_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=True, position=OverlayCorner.TOP_LEFT, scale=2.0),
        day_dial=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )
    capture_time = datetime.datetime(2026, 11, 28, 14, 30)

    small_result = apply_frame_overlays(frame, capture_time, small_config)
    large_result = apply_frame_overlays(frame, capture_time, large_config)

    small_changed = _changed_mask(frame, small_result)
    large_changed = _changed_mask(frame, large_result)
    small_bbox = _bbox(small_changed)
    large_bbox = _bbox(large_changed)

    assert (small_bbox[2] - small_bbox[0], small_bbox[3] - small_bbox[1]) == (208, 20)
    assert (large_bbox[2] - large_bbox[0], large_bbox[3] - large_bbox[1]) == (408, 33)
    assert (int(small_changed.sum()), int(large_changed.sum())) == (4114, 13416)


def test_grow_day_dial_pill_with_scale_multiplier() -> None:
    frame = PIL.Image.new("RGB", (640, 480), (240, 240, 240))
    small_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=False, position=OverlayCorner.TOP_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )
    large_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=False, position=OverlayCorner.TOP_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=OverlayCorner.BOTTOM_RIGHT, scale=2.0),
    )
    capture_time = datetime.datetime(2026, 11, 28, 14, 30)

    small_result = apply_frame_overlays(frame, capture_time, small_config)
    large_result = apply_frame_overlays(frame, capture_time, large_config)

    small_changed = _changed_mask(frame, small_result)
    large_changed = _changed_mask(frame, large_result)
    small_bbox = _bbox(small_changed)
    large_bbox = _bbox(large_changed)

    assert (small_bbox[2] - small_bbox[0], small_bbox[3] - small_bbox[1]) == (37, 37)
    assert (large_bbox[2] - large_bbox[0], large_bbox[3] - large_bbox[1]) == (66, 66)
    assert (int(small_changed.sum()), int(large_changed.sum())) == (1329, 4316)


@pytest.mark.parametrize(
    ("corner", "pill_bbox", "text_bbox", "ring_bbox"),
    [
        pytest.param(
            OverlayCorner.TOP_LEFT,
            (10, 10, 253, 47),
            (17, 22, 213, 34),
            (220, 14, 249, 43),
            id="top-left",
        ),
        pytest.param(
            OverlayCorner.TOP_RIGHT,
            (387, 10, 630, 47),
            (394, 22, 590, 34),
            (597, 14, 626, 43),
            id="top-right",
        ),
        pytest.param(
            OverlayCorner.BOTTOM_LEFT,
            (10, 433, 253, 470),
            (17, 445, 213, 457),
            (220, 437, 249, 466),
            id="bottom-left",
        ),
        pytest.param(
            OverlayCorner.BOTTOM_RIGHT,
            (387, 433, 630, 470),
            (394, 445, 590, 457),
            (597, 437, 626, 466),
            id="bottom-right",
        ),
    ],
)
def test_render_same_corner_overlays_in_one_pill(
    corner: OverlayCorner,
    pill_bbox: tuple[int, int, int, int],
    text_bbox: tuple[int, int, int, int],
    ring_bbox: tuple[int, int, int, int],
) -> None:
    frame = PIL.Image.new("RGB", (640, 480), (240, 240, 240))
    overlay_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=True, position=corner, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=corner, scale=1.0),
    )

    result = apply_frame_overlays(frame, datetime.datetime(2026, 11, 28, 14, 30), overlay_config)

    result_pixels = numpy.asarray(result)
    changed_pixels = _changed_mask(frame, result)

    assert result.size == (640, 480)
    assert result.mode == "RGB"
    assert _connected_component_sizes(changed_pixels) == [8945]
    assert _bbox(changed_pixels) == pill_bbox
    assert _bbox(_colour_mask(result_pixels, PILL_TEXT_RGB)) == text_bbox
    assert _bbox(_colour_mask(result_pixels, DIAL_RING_RGB)) == ring_bbox
    # The caption and the dial are two disjoint sub-regions of one pill.
    assert text_bbox[2] <= ring_bbox[0]
    assert pill_bbox[0] <= text_bbox[0]
    assert pill_bbox[1] <= min(text_bbox[1], ring_bbox[1])
    assert max(text_bbox[3], ring_bbox[3]) <= pill_bbox[3]


def test_pack_same_corner_overlays_tighter_than_two_separate_pills() -> None:
    frame = PIL.Image.new("RGB", (640, 480), (240, 240, 240))
    overlay_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=True, position=OverlayCorner.BOTTOM_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=OverlayCorner.BOTTOM_LEFT, scale=1.0),
    )

    same_corner_result = apply_frame_overlays(
        frame, datetime.datetime(2026, 11, 28, 14, 30), overlay_config
    )
    separate_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=True, position=OverlayCorner.BOTTOM_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )
    separate_result = apply_frame_overlays(
        frame, datetime.datetime(2026, 11, 28, 14, 30), separate_config
    )

    same_corner_changed = _changed_mask(frame, same_corner_result)
    separate_changed = _changed_mask(frame, separate_result)
    same_corner_bbox = _bbox(same_corner_changed)
    separate_bbox = _bbox(separate_changed)

    assert same_corner_bbox == (10, 433, 253, 470)
    assert separate_bbox == (10, 433, 630, 470)
    assert (int(same_corner_changed.sum()), int(separate_changed.sum())) == (8945, 5443)
    assert _connected_component_sizes(same_corner_changed) == [8945]
    assert _connected_component_sizes(separate_changed) == [4114, 1329]


@pytest.mark.parametrize(
    ("frame_size", "frame_colour", "changed_bbox", "changed_pixel_count"),
    [
        pytest.param((32, 32), (240, 240, 240), (1, 1, 25, 6), 116, id="thirty-two-pixel-square"),
        pytest.param((16, 16), (12, 200, 90), (0, 1, 16, 6), 78, id="sixteen-pixel-square"),
        pytest.param((8, 8), (30, 40, 50), (0, 1, 8, 6), 38, id="eight-pixel-square"),
    ],
)
def test_render_tiny_canvas_without_zero_pixel_dimensions(
    frame_size: tuple[int, int],
    frame_colour: tuple[int, int, int],
    changed_bbox: tuple[int, int, int, int],
    changed_pixel_count: int,
) -> None:
    frame = PIL.Image.new("RGB", frame_size, frame_colour)
    overlay_config = OverlayConfig(
        language=Language.DE,
        timestamp=OverlayPlacement(enabled=True, position=OverlayCorner.TOP_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=OverlayCorner.TOP_LEFT, scale=1.0),
    )

    result = apply_frame_overlays(
        frame, datetime.datetime(2026, 11, 28, 23, 59, 59), overlay_config
    )

    changed_pixels = _changed_mask(frame, result)

    assert result.size == frame_size
    assert result.mode == "RGB"
    assert _bbox(changed_pixels) == changed_bbox
    assert int(changed_pixels.sum()) == changed_pixel_count


def test_render_german_timestamp_distinct_from_english() -> None:
    frame = PIL.Image.new("RGB", (640, 480), (240, 240, 240))
    english_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=True, position=OverlayCorner.TOP_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )
    german_config = OverlayConfig(
        language=Language.DE,
        timestamp=OverlayPlacement(enabled=True, position=OverlayCorner.TOP_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )
    capture_time = datetime.datetime(2026, 11, 8, 14, 30)

    english_result = apply_frame_overlays(frame, capture_time, english_config)
    english_bytes = english_result.tobytes()
    german_result = apply_frame_overlays(frame, capture_time, german_config)

    english_pixels = numpy.asarray(english_result)
    german_pixels = numpy.asarray(german_result)
    differing_pixels = (english_pixels != german_pixels).any(axis=2)

    assert _bbox(_changed_mask(frame, english_result)) == (10, 10, 218, 30)
    assert _bbox(_changed_mask(frame, german_result)) == (10, 10, 208, 30)
    assert _bbox(differing_pixels) == (25, 10, 218, 30)
    assert english_result.tobytes() == english_bytes
    assert english_bytes != german_result.tobytes()


@pytest.mark.parametrize(
    ("frame_colour", "expected_pill_pixel", "changed_bbox"),
    [
        pytest.param(MID_GREY_RGB, (48, 48, 48), (10, 10, 218, 30), id="mid-grey"),
        pytest.param((200, 120, 40), (75, 45, 15), (10, 10, 218, 30), id="warm-brown"),
        # Over black the darkened pill equals the frame, so only the glyph ink changes.
        pytest.param((0, 0, 0), (0, 0, 0), (15, 14, 214, 26), id="black"),
    ],
)
def test_composite_semi_transparent_pill_over_known_frame_colour(
    frame_colour: tuple[int, int, int],
    expected_pill_pixel: tuple[int, int, int],
    changed_bbox: tuple[int, int, int, int],
) -> None:
    frame = PIL.Image.new("RGB", (640, 480), frame_colour)
    overlay_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=True, position=OverlayCorner.TOP_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_RIGHT, scale=1.0),
    )

    result = apply_frame_overlays(frame, datetime.datetime(2026, 11, 28, 14, 30), overlay_config)

    result_pixels = numpy.asarray(result)
    pill_bbox = _bbox(_changed_mask(frame, result))

    assert result.mode == "RGB"
    assert pill_bbox == changed_bbox
    # 63% opaque black keeps the frame visible: round(c * (1 - 160 / 255)) per channel,
    # so an opaque pill would read (0, 0, 0) here instead of the frame's blend.
    assert tuple(int(channel) for channel in result_pixels[15, 100]) == expected_pill_pixel


def test_draw_dial_ring_with_clamped_stroke_width() -> None:
    frame = PIL.Image.new("RGB", (64, 64), (240, 240, 240))
    overlay_config = OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(enabled=False, position=OverlayCorner.BOTTOM_LEFT, scale=1.0),
        day_dial=OverlayPlacement(enabled=True, position=OverlayCorner.TOP_LEFT, scale=1.0),
    )

    result = apply_frame_overlays(frame, datetime.datetime(2026, 11, 28, 14, 30), overlay_config)

    result_pixels = numpy.asarray(result)
    ring_mask = _colour_mask(result_pixels, DIAL_RING_RGB)
    pie_mask = _colour_mask(result_pixels, DIAL_PIE_RGB)

    # A 64 px short edge gives round(0.06 * 64) = 4 px of outer diameter and
    # round(0.12 * 4) = 0 px of stroke, so this ring only exists because the
    # stroke width floors at one pixel.
    assert result.size == (64, 64)
    assert result.mode == "RGB"
    assert _bbox(ring_mask) == (2, 2, 6, 6)
    assert int(ring_mask.sum()) == 8
    assert _bbox(pie_mask) == (3, 3, 5, 5)
    assert int(pie_mask.sum()) == 3
