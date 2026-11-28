"""Verify the localized timestamp, duration, and Gap Slate text formatting."""

import datetime

import pytest

from i2v._localization import (
    format_gap_slate_header,
    format_gap_slate_range,
    format_human_duration,
    format_localized_timestamp,
)
from i2v._models import Language


@pytest.mark.parametrize(
    ("capture_local_time", "language", "expected"),
    [
        pytest.param(
            datetime.datetime(2024, 2, 26, 7, 5),
            Language.EN,
            "Mon 2024-02-26 07:05",
            id="en-monday",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 27, 7, 5),
            Language.EN,
            "Tue 2024-02-27 07:05",
            id="en-tuesday",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 28, 7, 5),
            Language.EN,
            "Wed 2024-02-28 07:05",
            id="en-wednesday",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 29, 7, 5),
            Language.EN,
            "Thu 2024-02-29 07:05",
            id="en-thursday",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 1, 7, 5),
            Language.EN,
            "Fri 2024-03-01 07:05",
            id="en-friday",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 2, 7, 5),
            Language.EN,
            "Sat 2024-03-02 07:05",
            id="en-saturday",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 3, 7, 5),
            Language.EN,
            "Sun 2024-03-03 07:05",
            id="en-sunday",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 26, 7, 5),
            Language.DE,
            "Mo 26.02.2024 07:05",
            id="de-monday",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 27, 7, 5),
            Language.DE,
            "Di 27.02.2024 07:05",
            id="de-tuesday",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 28, 7, 5),
            Language.DE,
            "Mi 28.02.2024 07:05",
            id="de-wednesday",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 29, 7, 5),
            Language.DE,
            "Do 29.02.2024 07:05",
            id="de-thursday",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 1, 7, 5),
            Language.DE,
            "Fr 01.03.2024 07:05",
            id="de-friday",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 2, 7, 5),
            Language.DE,
            "Sa 02.03.2024 07:05",
            id="de-saturday",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 3, 7, 5),
            Language.DE,
            "So 03.03.2024 07:05",
            id="de-sunday",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 29, 12, 34),
            Language.EN,
            "Thu 2024-02-29 12:34",
            id="en-leap-day",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 29, 12, 34),
            Language.DE,
            "Do 29.02.2024 12:34",
            id="de-leap-day",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 1, 0, 0),
            Language.EN,
            "Fri 2024-03-01 00:00",
            id="en-midnight-boundary",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 1, 0, 0),
            Language.DE,
            "Fr 01.03.2024 00:00",
            id="de-midnight-boundary",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 1, 23, 59),
            Language.EN,
            "Fri 2024-03-01 23:59",
            id="en-last-minute-boundary",
        ),
        pytest.param(
            datetime.datetime(2024, 3, 1, 23, 59),
            Language.DE,
            "Fr 01.03.2024 23:59",
            id="de-last-minute-boundary",
        ),
        pytest.param(
            datetime.datetime(2021, 6, 2, 18, 20),
            Language.DE,
            "Mi 02.06.2021 18:20",
            id="de-wednesday-differs-from-english-abbreviation",
        ),
    ],
)
def test_format_localized_timestamp(
    capture_local_time: datetime.datetime,
    language: Language,
    expected: str,
) -> None:
    """Format a capture wall-clock time with a locale-independent weekday name."""
    assert format_localized_timestamp(capture_local_time, language) == expected


@pytest.mark.parametrize(
    ("duration", "language", "expected"),
    [
        pytest.param(
            datetime.timedelta(seconds=0.4),
            Language.EN,
            "1s",
            id="en-sub-second-clamped-to-minimum",
        ),
        pytest.param(
            datetime.timedelta(seconds=0.0001),
            Language.EN,
            "1s",
            id="en-tiny-sub-second-clamped-to-minimum",
        ),
        pytest.param(
            datetime.timedelta(seconds=0.5),
            Language.EN,
            "1s",
            id="en-half-second-bankers-rounds-down-then-clamps",
        ),
        pytest.param(
            datetime.timedelta(seconds=1.4),
            Language.DE,
            "1s",
            id="de-near-second-rounds-down",
        ),
        pytest.param(
            datetime.timedelta(seconds=1.5),
            Language.EN,
            "2s",
            id="en-one-and-a-half-seconds-bankers-rounds-up",
        ),
        pytest.param(
            datetime.timedelta(seconds=2.5),
            Language.EN,
            "2s",
            id="en-two-and-a-half-seconds-bankers-rounds-to-even-down",
        ),
        pytest.param(
            datetime.timedelta(seconds=3.5),
            Language.EN,
            "4s",
            id="en-three-and-a-half-seconds-bankers-rounds-to-even-up",
        ),
        pytest.param(
            datetime.timedelta(seconds=2.5),
            Language.DE,
            "2s",
            id="de-two-and-a-half-seconds-bankers-rounds-to-even-down",
        ),
        pytest.param(
            datetime.timedelta(seconds=3.5),
            Language.DE,
            "4s",
            id="de-three-and-a-half-seconds-bankers-rounds-to-even-up",
        ),
        pytest.param(
            datetime.timedelta(seconds=-30),
            Language.EN,
            "1s",
            id="en-negative-duration-clamped-to-minimum",
        ),
        pytest.param(
            datetime.timedelta(seconds=45),
            Language.EN,
            "45s",
            id="en-single-second-component",
        ),
        pytest.param(
            datetime.timedelta(hours=1),
            Language.EN,
            "1h",
            id="en-single-hour-component",
        ),
        pytest.param(
            datetime.timedelta(days=2),
            Language.DE,
            "2T",
            id="de-single-day-component",
        ),
        pytest.param(
            datetime.timedelta(days=2, hours=3, minutes=4, seconds=5),
            Language.EN,
            "2d 3h 4m 5s",
            id="en-all-components",
        ),
        pytest.param(
            datetime.timedelta(days=2, hours=3, minutes=4, seconds=5),
            Language.DE,
            "2T 3h 4m 5s",
            id="de-all-components",
        ),
        pytest.param(
            datetime.timedelta(hours=1, minutes=30),
            Language.EN,
            "1h 30m",
            id="en-hours-and-minutes",
        ),
        pytest.param(
            datetime.timedelta(seconds=59.6),
            Language.EN,
            "1m",
            id="en-rounding-carries-into-minute",
        ),
        pytest.param(
            datetime.timedelta(seconds=86399.6),
            Language.EN,
            "1d",
            id="en-rounding-carries-into-day",
        ),
        pytest.param(
            datetime.timedelta(seconds=86399.6),
            Language.DE,
            "1T",
            id="de-rounding-carries-into-day",
        ),
    ],
)
def test_format_human_duration(
    duration: datetime.timedelta,
    language: Language,
    expected: str,
) -> None:
    """Format a duration with only its non-zero components and a one-second minimum."""
    assert format_human_duration(duration, language) == expected


@pytest.mark.parametrize(
    ("skipped_duration", "language", "expected"),
    [
        pytest.param(
            datetime.timedelta(minutes=1, seconds=30),
            Language.EN,
            "GAP \u00b7 +1m 30s",
            id="en-gap-slate-header",
        ),
        pytest.param(
            datetime.timedelta(minutes=1, seconds=30),
            Language.DE,
            "LÜCKE \u00b7 +1m 30s",
            id="de-gap-slate-header",
        ),
        pytest.param(
            datetime.timedelta(days=2, hours=3, minutes=4, seconds=5),
            Language.DE,
            "LÜCKE \u00b7 +2T 3h 4m 5s",
            id="de-gap-slate-header-all-components",
        ),
    ],
)
def test_format_gap_slate_header(
    skipped_duration: datetime.timedelta,
    language: Language,
    expected: str,
) -> None:
    """Format the Gap Slate header with the localized label and skipped duration."""
    assert format_gap_slate_header(skipped_duration, language) == expected


@pytest.mark.parametrize(
    ("previous_local_time", "next_local_time", "language", "expected"),
    [
        pytest.param(
            datetime.datetime(2024, 2, 29, 7, 5),
            datetime.datetime(2024, 2, 29, 9, 15),
            Language.EN,
            "Thu 2024-02-29 07:05 \u2192 Thu 2024-02-29 09:15",
            id="en-gap-slate-range",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 29, 7, 5),
            datetime.datetime(2024, 2, 29, 9, 15),
            Language.DE,
            "Do 29.02.2024 07:05 \u2192 Do 29.02.2024 09:15",
            id="de-gap-slate-range",
        ),
        pytest.param(
            datetime.datetime(2024, 2, 28, 23, 59),
            datetime.datetime(2024, 3, 1, 0, 0),
            Language.DE,
            "Mi 28.02.2024 23:59 \u2192 Fr 01.03.2024 00:00",
            id="de-gap-slate-range-across-midnight",
        ),
    ],
)
def test_format_gap_slate_range(
    previous_local_time: datetime.datetime,
    next_local_time: datetime.datetime,
    language: Language,
    expected: str,
) -> None:
    """Format the Gap Slate range line from the two boundary capture timestamps."""
    assert format_gap_slate_range(previous_local_time, next_local_time, language) == expected


@pytest.mark.parametrize(
    (
        "language",
        "expected_timestamp",
        "expected_duration",
        "expected_header",
        "expected_range",
    ),
    [
        pytest.param(
            Language("en"),
            "Thu 2024-02-29 07:05",
            "2d 3h 4m 5s",
            "GAP \u00b7 +1m 30s",
            "Thu 2024-02-29 07:05 \u2192 Thu 2024-02-29 09:15",
            id="en-built-from-cli-value",
        ),
        pytest.param(
            Language("de"),
            "Do 29.02.2024 07:05",
            "2T 3h 4m 5s",
            "LÜCKE \u00b7 +1m 30s",
            "Do 29.02.2024 07:05 \u2192 Do 29.02.2024 09:15",
            id="de-built-from-cli-value",
        ),
        # A raw CLI string is equal to but not identical with the matching enum
        # member, so these rows reject any identity-based language dispatch.
        pytest.param(
            "en",
            "Thu 2024-02-29 07:05",
            "2d 3h 4m 5s",
            "GAP \u00b7 +1m 30s",
            "Thu 2024-02-29 07:05 \u2192 Thu 2024-02-29 09:15",
            id="en-raw-cli-string",
        ),
        pytest.param(
            "de",
            "Do 29.02.2024 07:05",
            "2T 3h 4m 5s",
            "LÜCKE \u00b7 +1m 30s",
            "Do 29.02.2024 07:05 \u2192 Do 29.02.2024 09:15",
            id="de-raw-cli-string",
        ),
    ],
)
def test_language_value_formats_consistently(
    language: Language,
    expected_timestamp: str,
    expected_duration: str,
    expected_header: str,
    expected_range: str,
) -> None:
    """Format every surface in one language so no hybrid layout can slip through."""
    capture_local_time = datetime.datetime(2024, 2, 29, 7, 5)
    next_local_time = datetime.datetime(2024, 2, 29, 9, 15)
    skipped_duration = datetime.timedelta(minutes=1, seconds=30)
    long_duration = datetime.timedelta(days=2, hours=3, minutes=4, seconds=5)
    assert format_localized_timestamp(capture_local_time, language) == expected_timestamp
    assert format_human_duration(long_duration, language) == expected_duration
    assert format_gap_slate_header(skipped_duration, language) == expected_header
    assert format_gap_slate_range(capture_local_time, next_local_time, language) == expected_range


def test_gap_slate_uses_normative_separator_codepoints() -> None:
    """Assert the Gap Slate separators are U+00B7 MIDDLE DOT and U+2192 RIGHTWARDS ARROW."""
    header = format_gap_slate_header(datetime.timedelta(minutes=1, seconds=30), Language.EN)
    range_line = format_gap_slate_range(
        datetime.datetime(2024, 2, 29, 7, 5),
        datetime.datetime(2024, 2, 29, 9, 15),
        Language.EN,
    )
    header_separator = header[len("GAP") + 1]
    range_separator = range_line[len("Thu 2024-02-29 07:05") + 1]
    assert ord(header_separator) == 0x00B7
    assert ord(range_separator) == 0x2192
