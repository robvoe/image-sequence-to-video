"""Verify the synthetic Gap Slate frame renderer."""

import datetime

import numpy
import numpy.typing
import PIL.Image
import pytest

from i2v._models import FrameDimensions, Language, TemporalGap
from i2v._slates import render_gap_slate_frame

BACKGROUND_COLOUR = numpy.array([20, 20, 20])


def _split_ink_bands(
    ink: numpy.typing.NDArray[numpy.bool_],
) -> tuple[
    numpy.typing.NDArray[numpy.bool_],
    numpy.typing.NDArray[numpy.bool_],
    int,
]:
    """Return the header band, the range band, and the blank row count between them."""
    inked_rows = ink.any(axis=1)
    first_ink_row = int(numpy.flatnonzero(inked_rows)[0])
    last_ink_row = int(numpy.flatnonzero(inked_rows)[-1])
    block_rows = inked_rows[first_ink_row : last_ink_row + 1]
    blank_row_starts = numpy.flatnonzero(~block_rows & numpy.roll(block_rows, 1))
    blank_row_ends = numpy.flatnonzero(~block_rows & numpy.roll(block_rows, -1))
    widest_gap_index = int(numpy.argmax(blank_row_ends - blank_row_starts))
    line_gap_start = first_ink_row + int(blank_row_starts[widest_gap_index])
    line_gap_end = first_ink_row + int(blank_row_ends[widest_gap_index])
    return (
        ink[first_ink_row:line_gap_start, :],
        ink[line_gap_end + 1 : last_ink_row + 1, :],
        int(blank_row_ends[widest_gap_index] - blank_row_starts[widest_gap_index]) + 1,
    )


@pytest.mark.parametrize(
    ("gap", "target_dimensions", "language", "expected_byte_count"),
    [
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            FrameDimensions(width=1280, height=720),
            Language.EN,
            1280 * 720 * 3,
            id="landscape-720p",
        ),
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            FrameDimensions(width=720, height=1280),
            Language.DE,
            720 * 1280 * 3,
            id="portrait-720p",
        ),
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            FrameDimensions(width=600, height=600),
            Language.DE,
            600 * 600 * 3,
            id="square-600",
        ),
        pytest.param(
            TemporalGap(
                before_index=2,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 7, 0, 0),
                skipped_duration=datetime.timedelta(hours=1),
            ),
            FrameDimensions(width=32, height=18),
            Language.EN,
            32 * 18 * 3,
            id="tiny-32x18",
        ),
    ],
)
def test_render_gap_slate_frame_returns_exact_rgb24_payload(
    gap: TemporalGap,
    target_dimensions: FrameDimensions,
    language: Language,
    expected_byte_count: int,
) -> None:
    payload = render_gap_slate_frame(gap, target_dimensions, language)

    assert len(payload) == expected_byte_count


@pytest.mark.parametrize(
    ("gap", "target_dimensions", "language"),
    [
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            FrameDimensions(width=1280, height=720),
            Language.EN,
            id="landscape-720p",
        ),
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            FrameDimensions(width=720, height=1280),
            Language.DE,
            id="portrait-720p",
        ),
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            FrameDimensions(width=600, height=600),
            Language.DE,
            id="square-600",
        ),
        pytest.param(
            TemporalGap(
                before_index=2,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 7, 0, 0),
                skipped_duration=datetime.timedelta(hours=1),
            ),
            FrameDimensions(width=32, height=18),
            Language.EN,
            id="tiny-32x18",
        ),
    ],
)
def test_render_gap_slate_frame_leaves_every_corner_at_background(
    gap: TemporalGap,
    target_dimensions: FrameDimensions,
    language: Language,
) -> None:
    payload = render_gap_slate_frame(gap, target_dimensions, language)
    image = PIL.Image.frombytes(
        "RGB",
        (target_dimensions.width, target_dimensions.height),
        payload,
    )

    frame_width = target_dimensions.width
    frame_height = target_dimensions.height

    assert image.getpixel((0, 0)) == (20, 20, 20)
    assert image.getpixel((frame_width - 1, 0)) == (20, 20, 20)
    assert image.getpixel((0, frame_height - 1)) == (20, 20, 20)
    assert image.getpixel((frame_width - 1, frame_height - 1)) == (20, 20, 20)


@pytest.mark.parametrize(
    ("gap", "target_dimensions", "language"),
    [
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            FrameDimensions(width=1280, height=720),
            Language.EN,
            id="landscape-720p",
        ),
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            FrameDimensions(width=720, height=1280),
            Language.DE,
            id="portrait-720p",
        ),
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            FrameDimensions(width=600, height=600),
            Language.DE,
            id="square-600",
        ),
    ],
)
def test_render_gap_slate_frame_inks_only_a_centred_text_block(
    gap: TemporalGap,
    target_dimensions: FrameDimensions,
    language: Language,
) -> None:
    payload = render_gap_slate_frame(gap, target_dimensions, language)
    image = PIL.Image.frombytes(
        "RGB",
        (target_dimensions.width, target_dimensions.height),
        payload,
    )
    ink = numpy.any(numpy.asarray(image) != BACKGROUND_COLOUR, axis=2)
    ink_fraction = float(ink.mean())

    assert 0.0 < ink_fraction < 0.10
    assert not ink[: target_dimensions.height // 4, :].any()
    assert not ink[3 * target_dimensions.height // 4 :, :].any()


@pytest.mark.parametrize(
    ("header_gap", "other_header_gap", "target_dimensions", "language", "other_language"),
    [
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            TemporalGap(
                before_index=120,
                previous_local_time=datetime.datetime(2026, 11, 28, 14, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 17, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            FrameDimensions(width=1280, height=720),
            Language.EN,
            Language.DE,
            id="equal-duration-equal-language-keeps-the-header-identical",
        ),
    ],
)
def test_render_gap_slate_frame_localizes_the_header_line(
    header_gap: TemporalGap,
    other_header_gap: TemporalGap,
    target_dimensions: FrameDimensions,
    language: Language,
    other_language: Language,
) -> None:
    header_payload = render_gap_slate_frame(header_gap, target_dimensions, language)
    other_header_payload = render_gap_slate_frame(
        other_header_gap,
        target_dimensions,
        language,
    )
    other_language_payload = render_gap_slate_frame(header_gap, target_dimensions, other_language)
    header_image = PIL.Image.frombytes(
        "RGB",
        (target_dimensions.width, target_dimensions.height),
        header_payload,
    )
    other_header_image = PIL.Image.frombytes(
        "RGB",
        (target_dimensions.width, target_dimensions.height),
        other_header_payload,
    )
    other_language_image = PIL.Image.frombytes(
        "RGB",
        (target_dimensions.width, target_dimensions.height),
        other_language_payload,
    )
    header_band, _, _ = _split_ink_bands(
        numpy.any(numpy.asarray(header_image) != BACKGROUND_COLOUR, axis=2)
    )
    other_header_band, _, _ = _split_ink_bands(
        numpy.any(numpy.asarray(other_header_image) != BACKGROUND_COLOUR, axis=2)
    )
    other_language_band, _, _ = _split_ink_bands(
        numpy.any(numpy.asarray(other_language_image) != BACKGROUND_COLOUR, axis=2)
    )

    assert numpy.array_equal(header_band, other_header_band)
    assert not numpy.array_equal(header_band, other_language_band)


@pytest.mark.parametrize(
    ("first_gap", "first_language", "second_gap", "second_language", "header_stays_identical"),
    [
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            Language.EN,
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            Language.DE,
            False,
            id="language-changes-the-range-line",
        ),
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            Language.EN,
            TemporalGap(
                before_index=120,
                previous_local_time=datetime.datetime(2026, 11, 28, 14, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 17, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            Language.EN,
            True,
            id="timestamps-change-the-range-line",
        ),
    ],
)
def test_render_gap_slate_frame_localizes_the_range_line(
    first_gap: TemporalGap,
    first_language: Language,
    second_gap: TemporalGap,
    second_language: Language,
    header_stays_identical: bool,
) -> None:
    first_payload = render_gap_slate_frame(first_gap, FrameDimensions(1280, 720), first_language)
    second_payload = render_gap_slate_frame(
        second_gap,
        FrameDimensions(width=1280, height=720),
        second_language,
    )
    first_image = PIL.Image.frombytes("RGB", (1280, 720), first_payload)
    second_image = PIL.Image.frombytes("RGB", (1280, 720), second_payload)
    first_header_band, first_range_band, _ = _split_ink_bands(
        numpy.any(numpy.asarray(first_image) != BACKGROUND_COLOUR, axis=2)
    )
    second_header_band, second_range_band, _ = _split_ink_bands(
        numpy.any(numpy.asarray(second_image) != BACKGROUND_COLOUR, axis=2)
    )
    is_header_identical = numpy.array_equal(first_header_band, second_header_band)

    assert is_header_identical is header_stays_identical
    assert not numpy.array_equal(first_range_band, second_range_band)


@pytest.mark.parametrize(
    ("gap", "target_dimensions", "language", "margin_column_count"),
    [
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            FrameDimensions(width=320, height=640),
            Language.EN,
            32,
            id="narrow-portrait-long-range-line",
        ),
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            FrameDimensions(width=320, height=640),
            Language.DE,
            32,
            id="narrow-portrait-long-range-line-german",
        ),
    ],
)
def test_render_gap_slate_frame_scales_long_lines_into_the_side_margins(
    gap: TemporalGap,
    target_dimensions: FrameDimensions,
    language: Language,
    margin_column_count: int,
) -> None:
    payload = render_gap_slate_frame(gap, target_dimensions, language)
    image = PIL.Image.frombytes(
        "RGB",
        (target_dimensions.width, target_dimensions.height),
        payload,
    )
    ink = numpy.any(numpy.asarray(image) != BACKGROUND_COLOUR, axis=2)

    assert not ink[:, :margin_column_count].any()
    assert not ink[:, target_dimensions.width - margin_column_count :].any()
    assert ink[:, target_dimensions.width // 2 - 20 : target_dimensions.width // 2 + 20].any()


@pytest.mark.parametrize(
    (
        "gap",
        "language",
        "expected_inked_column_count",
        "expected_last_inked_column",
        "expected_header_first_column",
        "expected_header_last_column",
    ),
    [
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            Language.EN,
            27,
            30,
            11,
            19,
            id="english-header-survives-range-line-cropped",
        ),
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            Language.DE,
            30,
            31,
            10,
            20,
            id="german-header-survives-range-line-cropped",
        ),
    ],
)
def test_render_gap_slate_frame_crops_an_unsqueezable_range_line_at_the_canvas_edge(
    gap: TemporalGap,
    language: Language,
    expected_inked_column_count: int,
    expected_last_inked_column: int,
    expected_header_first_column: int,
    expected_header_last_column: int,
) -> None:
    payload = render_gap_slate_frame(gap, FrameDimensions(width=32, height=18), language)
    image = PIL.Image.frombytes("RGB", (32, 18), payload)
    ink = numpy.any(numpy.asarray(image) != BACKGROUND_COLOUR, axis=2)
    inked_columns = numpy.flatnonzero(ink.any(axis=0))
    header_ink, range_ink, _ = _split_ink_bands(ink)
    header_columns = numpy.flatnonzero(header_ink.any(axis=0))
    range_columns = numpy.flatnonzero(range_ink.any(axis=0))

    assert int(inked_columns.size) == expected_inked_column_count
    assert int(inked_columns[0]) == 0
    assert int(inked_columns[-1]) == expected_last_inked_column
    assert int(header_columns[0]) == expected_header_first_column
    assert int(header_columns[-1]) == expected_header_last_column
    assert int(range_columns[0]) == 0
    assert int(range_columns[-1]) == expected_last_inked_column


@pytest.mark.parametrize(
    ("gap", "target_dimensions", "language", "vertical_midpoint_tolerance"),
    [
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            FrameDimensions(width=1280, height=720),
            Language.EN,
            2,
            id="landscape-720p",
        ),
        pytest.param(
            TemporalGap(
                before_index=5,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 9, 0, 0),
                skipped_duration=datetime.timedelta(hours=3),
            ),
            FrameDimensions(width=720, height=1280),
            Language.DE,
            2,
            id="portrait-720p",
        ),
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            FrameDimensions(width=600, height=600),
            Language.DE,
            2,
            id="square-600",
        ),
    ],
)
def test_render_gap_slate_frame_centres_the_text_block_vertically(
    gap: TemporalGap,
    target_dimensions: FrameDimensions,
    language: Language,
    vertical_midpoint_tolerance: int,
) -> None:
    payload = render_gap_slate_frame(gap, target_dimensions, language)
    image = PIL.Image.frombytes(
        "RGB",
        (target_dimensions.width, target_dimensions.height),
        payload,
    )
    ink = numpy.any(numpy.asarray(image) != BACKGROUND_COLOUR, axis=2)
    ink_rows = numpy.flatnonzero(ink.any(axis=1))
    ink_midpoint = (int(ink_rows[0]) + int(ink_rows[-1])) / 2

    assert abs(ink_midpoint - target_dimensions.height // 2) <= vertical_midpoint_tolerance


@pytest.mark.parametrize(
    ("gap", "target_dimensions", "language", "minimum_line_gap_rows"),
    [
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            FrameDimensions(width=1280, height=720),
            Language.DE,
            8,
            id="landscape-720p-multi-day-gap",
        ),
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            FrameDimensions(width=600, height=600),
            Language.EN,
            6,
            id="square-600-multi-day-gap",
        ),
    ],
)
def test_render_gap_slate_frame_stacks_two_separated_horizontal_lines(
    gap: TemporalGap,
    target_dimensions: FrameDimensions,
    language: Language,
    minimum_line_gap_rows: int,
) -> None:
    payload = render_gap_slate_frame(gap, target_dimensions, language)
    image = PIL.Image.frombytes(
        "RGB",
        (target_dimensions.width, target_dimensions.height),
        payload,
    )
    ink = numpy.any(numpy.asarray(image) != BACKGROUND_COLOUR, axis=2)
    header_ink, range_ink, line_gap_rows = _split_ink_bands(ink)
    header_columns = numpy.flatnonzero(header_ink.any(axis=0))
    range_columns = numpy.flatnonzero(range_ink.any(axis=0))

    assert line_gap_rows >= minimum_line_gap_rows
    assert int(header_columns[-1] - header_columns[0] + 1) > header_ink.shape[0]
    assert int(range_columns[-1] - range_columns[0] + 1) > range_ink.shape[0]


@pytest.mark.parametrize(
    ("gap", "target_dimensions", "language"),
    [
        pytest.param(
            TemporalGap(
                before_index=42,
                previous_local_time=datetime.datetime(2026, 11, 27, 18, 30, 0),
                next_local_time=datetime.datetime(2026, 11, 29, 21, 0, 0),
                skipped_duration=datetime.timedelta(days=2, hours=2, minutes=30),
            ),
            FrameDimensions(width=1280, height=720),
            Language.DE,
            id="landscape-720p-multi-day-gap",
        ),
    ],
)
def test_render_gap_slate_frame_is_deterministic(
    gap: TemporalGap,
    target_dimensions: FrameDimensions,
    language: Language,
) -> None:
    first_payload = render_gap_slate_frame(gap, target_dimensions, language)
    second_payload = render_gap_slate_frame(gap, target_dimensions, language)

    assert first_payload == second_payload
