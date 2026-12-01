"""Verify chronological ordering, Capture Cadence inference, and Temporal Gap detection."""

import datetime
import logging
import pathlib

import pytest

from i2v._errors import CadenceInferenceError, InsufficientSequenceError
from i2v._models import CadenceAnalysis, FrameDimensions, GapMode, SourceImageRecord, TemporalGap
from i2v._timeline import (
    analyze_cadence_and_gaps,
    compute_pair_active_elapsed,
    compute_pair_elapsed,
    compute_slate_frames_per_gap,
    sort_source_images,
)
from i2v._windows import WeeklySchedule, _pair_elapsed

# 2024-05-06 is a Monday, so the Monday-first week positions of a recurring daily
# Capture Window are 1440 minutes apart.
DAILY_0800_1800_INTERVALS: tuple[tuple[int, int], ...] = (
    (480, 1080),
    (1920, 2520),
    (3360, 3960),
    (4800, 5400),
    (6240, 6840),
    (7680, 8280),
    (9120, 9720),
)
DAILY_0800_0900_INTERVALS: tuple[tuple[int, int], ...] = (
    (480, 540),
    (1920, 1980),
    (3360, 3420),
    (4800, 4860),
    (6240, 6300),
    (7680, 7740),
    (9120, 9180),
)
DAILY_0000_0600_INTERVALS: tuple[tuple[int, int], ...] = (
    (0, 360),
    (1440, 1800),
    (2880, 3240),
    (4320, 4680),
    (5760, 6120),
    (7200, 7560),
    (8640, 9000),
)


@pytest.mark.parametrize(
    ("records", "expected_message_pattern"),
    [
        pytest.param((), "at least 2 valid Source Images are required", id="zero-records"),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            "at least 2 valid Source Images are required",
            id="one-record",
        ),
    ],
)
def test_sort_source_images_rejects_fewer_than_two_records(
    records: tuple[SourceImageRecord, ...],
    expected_message_pattern: str,
) -> None:
    with pytest.raises(InsufficientSequenceError, match=expected_message_pattern):
        sort_source_images(records)


@pytest.mark.parametrize(
    ("records", "expected_relative_paths"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/utc-camera.jpg"),
                    relative_posix_path="utc-camera.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 9, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    capture_offset=datetime.timedelta(0),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/east-camera.jpg"),
                    relative_posix_path="east-camera.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 10, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    capture_offset=datetime.timedelta(hours=2),
                ),
            ),
            ("east-camera.jpg", "utc-camera.jpg"),
            id="offset-instants-outrank-local-wall-clock",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/b/0002.jpg"),
                    relative_posix_path="b/0002.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    capture_offset=datetime.timedelta(hours=2),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/a/0001.jpg"),
                    relative_posix_path="a/0001.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    capture_offset=datetime.timedelta(hours=2),
                ),
            ),
            ("a/0001.jpg", "b/0002.jpg"),
            id="identical-instants-break-ties-by-relative-path",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon.jpg"),
                    relative_posix_path="noon.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 2, 1, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    capture_offset=datetime.timedelta(hours=12),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/night.jpg"),
                    relative_posix_path="night.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 23, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            ("night.jpg", "noon.jpg"),
            id="mixed-offsets-fall-back-to-naive-local-time",
        ),
    ],
)
def test_sort_source_images_returns_chronological_order(
    records: tuple[SourceImageRecord, ...],
    expected_relative_paths: tuple[str, ...],
) -> None:
    sorted_records = sort_source_images(records)

    assert tuple(record.relative_posix_path for record in sorted_records) == expected_relative_paths


@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/0750.jpg"),
                relative_posix_path="0750.jpg",
                capture_local_time=datetime.datetime(2024, 5, 1, 7, 50),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/0820.jpg"),
                relative_posix_path="0820.jpg",
                capture_local_time=datetime.datetime(2024, 5, 1, 8, 20),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            datetime.timedelta(minutes=30),
            id="same-offset-pair-keeps-local-difference",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/0130.jpg"),
                relative_posix_path="0130.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/0330.jpg"),
                relative_posix_path="0330.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 3, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            datetime.timedelta(hours=1),
            id="offset-change-pair-measures-true-instant",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/2300.jpg"),
                relative_posix_path="2300.jpg",
                capture_local_time=datetime.datetime(2024, 5, 1, 23, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/0100.jpg"),
                relative_posix_path="0100.jpg",
                capture_local_time=datetime.datetime(2024, 5, 2, 1, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=12),
            ),
            datetime.timedelta(hours=2),
            id="mixed-offsets-measure-naive-local-difference",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/0800.jpg"),
                relative_posix_path="0800.jpg",
                capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/0830.jpg"),
                relative_posix_path="0830.jpg",
                capture_local_time=datetime.datetime(2024, 5, 1, 8, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            datetime.timedelta(minutes=30),
            id="pairs-without-offsets-measure-naive-local-difference",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/utc-0800.jpg"),
                relative_posix_path="utc-0800.jpg",
                capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(0),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/utc-0820.jpg"),
                relative_posix_path="utc-0820.jpg",
                capture_local_time=datetime.datetime(2024, 5, 1, 8, 20),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(0),
            ),
            datetime.timedelta(minutes=20),
            id="zero-offset-pair-measures-true-instant",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/utc-0800.jpg"),
                relative_posix_path="utc-0800.jpg",
                capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(0),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/east-1045.jpg"),
                relative_posix_path="east-1045.jpg",
                capture_local_time=datetime.datetime(2024, 5, 1, 10, 45),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            datetime.timedelta(minutes=45),
            id="zero-offset-is-not-a-missing-offset",
        ),
    ],
)
def test_compute_pair_elapsed(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    expected: datetime.timedelta,
) -> None:
    assert compute_pair_elapsed(previous, current) == expected


@pytest.mark.parametrize(
    ("schedule_intervals", "windows_configured"),
    [
        pytest.param(None, False, id="no-schedule-measures-wall-clock-elapsed"),
        pytest.param(
            DAILY_0800_1800_INTERVALS,
            False,
            id="unconfigured-windows-measure-wall-clock-elapsed",
        ),
        pytest.param(None, True, id="missing-schedule-measures-wall-clock-elapsed"),
    ],
)
def test_compute_pair_active_elapsed_falls_back_to_wall_clock_elapsed(
    schedule_intervals: tuple[tuple[int, int], ...] | None,
    windows_configured: bool,
) -> None:
    previous = SourceImageRecord(
        path=pathlib.Path("/photos/1750.jpg"),
        relative_posix_path="1750.jpg",
        capture_local_time=datetime.datetime(2024, 5, 6, 17, 50),
        oriented_dimensions=FrameDimensions(width=6000, height=4000),
    )
    current = SourceImageRecord(
        path=pathlib.Path("/photos/0800.jpg"),
        relative_posix_path="0800.jpg",
        capture_local_time=datetime.datetime(2024, 5, 7, 8, 0),
        oriented_dimensions=FrameDimensions(width=6000, height=4000),
    )

    elapsed = compute_pair_active_elapsed(
        previous,
        current,
        None if schedule_intervals is None else WeeklySchedule(intervals=schedule_intervals),
        windows_configured=windows_configured,
    )

    assert elapsed == datetime.timedelta(hours=14, minutes=10)


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals", "expected_elapsed"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/0900.jpg"),
                relative_posix_path="0900.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/0945.jpg"),
                relative_posix_path="0945.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 45),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(minutes=45),
            id="pair-inside-the-window-keeps-its-wall-clock-time",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/1750.jpg"),
                relative_posix_path="1750.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 17, 50),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/0800.jpg"),
                relative_posix_path="0800.jpg",
                capture_local_time=datetime.datetime(2024, 5, 7, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(minutes=10),
            id="excluded-night-stitches-to-the-active-tail",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/1830.jpg"),
                relative_posix_path="1830.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 18, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/1930.jpg"),
                relative_posix_path="1930.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 19, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(0),
            id="pair-outside-the-window-contributes-nothing",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/0900.jpg"),
                relative_posix_path="0900.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/1100.jpg"),
                relative_posix_path="1100.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 11, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(hours=2),
            id="outage-inside-the-window-keeps-its-full-span",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-0700.jpg"),
                relative_posix_path="spring-0700.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 7, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-1000.jpg"),
                relative_posix_path="spring-1000.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 10, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(hours=1),
            id="spring-offset-change-takes-the-smaller-integral",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/autumn-0830.jpg"),
                relative_posix_path="autumn-0830.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 8, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/autumn-0930.jpg"),
                relative_posix_path="autumn-0930.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 9, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(hours=1, minutes=30),
            id="autumn-offset-change-takes-the-smaller-integral",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/fold-0230.jpg"),
                relative_posix_path="fold-0230.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/fold-0210.jpg"),
                relative_posix_path="fold-0210.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 10),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            DAILY_0000_0600_INTERVALS,
            datetime.timedelta(minutes=40),
            id="dst-fold-pair-measures-true-instants-not-the-rewound-clock",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/inverted-0910.jpg"),
                relative_posix_path="inverted-0910.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 10),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/inverted-0900.jpg"),
                relative_posix_path="inverted-0900.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(0),
            id="inverted-mixed-offset-pair-contributes-nothing",
        ),
    ],
)
def test_compute_pair_active_elapsed_integrates_the_active_schedule(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_elapsed: datetime.timedelta,
) -> None:
    elapsed = compute_pair_active_elapsed(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == expected_elapsed


# `_windows._pair_elapsed` deliberately repeats the shared elapsed-time rule to keep
# that module's dependency edge one-way, so pinning the two implementations to the
# same basis is what keeps its unified zero guard honest.
@pytest.mark.parametrize(
    ("previous", "current", "expected"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-0130.jpg"),
                relative_posix_path="spring-0130.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-0330.jpg"),
                relative_posix_path="spring-0330.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 3, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            datetime.timedelta(hours=1),
            id="both-offsets-advancing-clock",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/autumn-0100.jpg"),
                relative_posix_path="autumn-0100.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 1, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/autumn-0200.jpg"),
                relative_posix_path="autumn-0200.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            datetime.timedelta(hours=2),
            id="both-offsets-rewinding-clock",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/east-0800.jpg"),
                relative_posix_path="east-0800.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/local-0830.jpg"),
                relative_posix_path="local-0830.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 8, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            datetime.timedelta(minutes=30),
            id="previous-offset-only-falls-back-to-local-time",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/local-0800.jpg"),
                relative_posix_path="local-0800.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/east-0915.jpg"),
                relative_posix_path="east-0915.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 15),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=3),
            ),
            datetime.timedelta(hours=1, minutes=15),
            id="current-offset-only-falls-back-to-local-time",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/plain-0800.jpg"),
                relative_posix_path="plain-0800.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/plain-0830.jpg"),
                relative_posix_path="plain-0830.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 8, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            datetime.timedelta(minutes=30),
            id="no-offsets-measure-local-time",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/equal-0900.jpg"),
                relative_posix_path="equal-0900.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/equal-0900-twin.jpg"),
                relative_posix_path="equal-0900-twin.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            datetime.timedelta(0),
            id="equal-timestamps-with-equal-offsets",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/equal-east-0900.jpg"),
                relative_posix_path="equal-east-0900.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/equal-central-0900.jpg"),
                relative_posix_path="equal-central-0900.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            datetime.timedelta(hours=1),
            id="equal-timestamps-with-differing-offsets",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/micro-080000.jpg"),
                relative_posix_path="micro-080000.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 8, 0, 0, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/micro-080000-2.jpg"),
                relative_posix_path="micro-080000-2.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 8, 0, 0, 2),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            datetime.timedelta(microseconds=2),
            id="sub-second-difference-survives-the-instant-conversion",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/pacific-2200.jpg"),
                relative_posix_path="pacific-2200.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 22, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=-5),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/pacific-0100.jpg"),
                relative_posix_path="pacific-0100.jpg",
                capture_local_time=datetime.datetime(2024, 5, 7, 1, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=-5),
            ),
            datetime.timedelta(hours=3),
            id="negative-offsets-measure-true-instants",
        ),
    ],
)
def test_private_pair_elapsed_matches_the_shared_elapsed_rule(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    expected: datetime.timedelta,
) -> None:
    assert _pair_elapsed(previous, current) == expected
    assert compute_pair_elapsed(previous, current) == expected


@pytest.mark.parametrize(
    ("sorted_records", "expected_analysis"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0900.jpg"),
                    relative_posix_path="0900.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1100.jpg"),
                    relative_posix_path="1100.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 11, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1200.jpg"),
                    relative_posix_path="1200.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            CadenceAnalysis(
                capture_cadence=datetime.timedelta(hours=1),
                cadence_is_configured=False,
                temporal_gaps=(
                    TemporalGap(
                        before_index=3,
                        previous_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                        next_local_time=datetime.datetime(2024, 5, 1, 11, 0),
                        skipped_duration=datetime.timedelta(hours=2),
                    ),
                ),
            ),
            id="odd-interval-count-takes-middle-interval",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0900.jpg"),
                    relative_posix_path="0900.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1100.jpg"),
                    relative_posix_path="1100.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 11, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            CadenceAnalysis(
                capture_cadence=datetime.timedelta(minutes=90),
                cadence_is_configured=False,
                temporal_gaps=(),
            ),
            id="even-interval-count-averages-two-middle-intervals",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/080000.jpg"),
                    relative_posix_path="080000.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/080010.jpg"),
                    relative_posix_path="080010.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/080020.jpg"),
                    relative_posix_path="080020.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0, 20),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/080045.jpg"),
                    relative_posix_path="080045.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0, 45),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            CadenceAnalysis(
                capture_cadence=datetime.timedelta(seconds=10),
                cadence_is_configured=False,
                temporal_gaps=(
                    TemporalGap(
                        before_index=4,
                        previous_local_time=datetime.datetime(2024, 5, 1, 8, 0, 20),
                        next_local_time=datetime.datetime(2024, 5, 1, 8, 0, 45),
                        skipped_duration=datetime.timedelta(seconds=25),
                    ),
                ),
            ),
            id="inferred-median-drives-gap-multiplier-threshold",
        ),
    ],
)
def test_analyze_cadence_and_gaps_infers_median_cadence(
    sorted_records: tuple[SourceImageRecord, ...],
    expected_analysis: CadenceAnalysis,
) -> None:
    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=None,
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
    )

    assert analysis == expected_analysis


@pytest.mark.parametrize(
    ("sorted_records", "configured_cadence", "expected_analysis"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0900.jpg"),
                    relative_posix_path="0900.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1100.jpg"),
                    relative_posix_path="1100.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 11, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            datetime.timedelta(hours=1),
            CadenceAnalysis(
                capture_cadence=datetime.timedelta(hours=1),
                cadence_is_configured=True,
                temporal_gaps=(
                    TemporalGap(
                        before_index=3,
                        previous_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                        next_local_time=datetime.datetime(2024, 5, 1, 11, 0),
                        skipped_duration=datetime.timedelta(hours=2),
                    ),
                ),
            ),
            id="configured-cadence-drives-gap-detection",
        ),
    ],
)
def test_analyze_cadence_and_gaps_uses_configured_cadence(
    sorted_records: tuple[SourceImageRecord, ...],
    configured_cadence: datetime.timedelta,
    expected_analysis: CadenceAnalysis,
) -> None:
    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=configured_cadence,
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
    )

    assert analysis == expected_analysis


@pytest.mark.parametrize(
    ("sorted_records", "gap_mode", "expected_gaps"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0810.jpg"),
                    relative_posix_path="0810.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1000.jpg"),
                    relative_posix_path="1000.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 10, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            GapMode.SLATE,
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                    next_local_time=datetime.datetime(2024, 5, 1, 10, 0),
                    skipped_duration=datetime.timedelta(hours=1, minutes=50),
                ),
            ),
            id="slate-mode-reports-temporal-gaps",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0810.jpg"),
                    relative_posix_path="0810.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1000.jpg"),
                    relative_posix_path="1000.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 10, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            GapMode.NONE,
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                    next_local_time=datetime.datetime(2024, 5, 1, 10, 0),
                    skipped_duration=datetime.timedelta(hours=1, minutes=50),
                ),
            ),
            id="none-mode-still-reports-temporal-gaps",
        ),
    ],
)
def test_analyze_cadence_and_gaps_reports_gaps_in_both_modes(
    sorted_records: tuple[SourceImageRecord, ...],
    gap_mode: GapMode,
    expected_gaps: tuple[TemporalGap, ...],
) -> None:
    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=datetime.timedelta(minutes=10),
        gap_multiplier=1.5,
        gap_mode=gap_mode,
    )

    assert analysis.temporal_gaps == expected_gaps


@pytest.mark.parametrize(
    ("sorted_records", "expected_gaps"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0930.jpg"),
                    relative_posix_path="0930.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 9, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            (),
            id="elapsed-equal-to-threshold-is-not-a-gap",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/093001.jpg"),
                    relative_posix_path="093001.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 9, 30, 1),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            (
                TemporalGap(
                    before_index=2,
                    previous_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    next_local_time=datetime.datetime(2024, 5, 1, 9, 30, 1),
                    skipped_duration=datetime.timedelta(hours=1, minutes=30, seconds=1),
                ),
            ),
            id="elapsed-above-threshold-is-a-gap",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0130.jpg"),
                    relative_posix_path="0130.jpg",
                    capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    capture_offset=datetime.timedelta(hours=1),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0330.jpg"),
                    relative_posix_path="0330.jpg",
                    capture_local_time=datetime.datetime(2024, 3, 31, 3, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    capture_offset=datetime.timedelta(hours=2),
                ),
            ),
            (),
            id="offset-change-across-dst-transition-is-not-a-gap",
        ),
    ],
)
def test_analyze_cadence_and_gaps_applies_strict_gap_threshold(
    sorted_records: tuple[SourceImageRecord, ...],
    expected_gaps: tuple[TemporalGap, ...],
) -> None:
    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=datetime.timedelta(hours=1),
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
    )

    assert analysis.temporal_gaps == expected_gaps


@pytest.mark.parametrize(
    ("sorted_records", "expected_analysis"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0100.jpg"),
                    relative_posix_path="0100.jpg",
                    capture_local_time=datetime.datetime(2024, 10, 27, 1, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    capture_offset=datetime.timedelta(hours=2),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0200.jpg"),
                    relative_posix_path="0200.jpg",
                    capture_local_time=datetime.datetime(2024, 10, 27, 2, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    capture_offset=datetime.timedelta(hours=1),
                ),
            ),
            CadenceAnalysis(
                capture_cadence=datetime.timedelta(hours=1),
                cadence_is_configured=True,
                temporal_gaps=(
                    TemporalGap(
                        before_index=2,
                        previous_local_time=datetime.datetime(2024, 10, 27, 1, 0),
                        next_local_time=datetime.datetime(2024, 10, 27, 2, 0),
                        skipped_duration=datetime.timedelta(hours=2),
                    ),
                ),
            ),
            id="autumn-offset-change-keeps-two-hour-true-instant",
        ),
    ],
)
def test_analyze_cadence_and_gaps_measures_autumn_offset_change(
    sorted_records: tuple[SourceImageRecord, ...],
    expected_analysis: CadenceAnalysis,
) -> None:
    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=datetime.timedelta(hours=1),
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
    )

    assert compute_pair_elapsed(sorted_records[0], sorted_records[1]) == datetime.timedelta(hours=2)
    assert analysis == expected_analysis


@pytest.mark.parametrize(
    ("sorted_records", "expected_analysis"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/080000.jpg"),
                    relative_posix_path="080000.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/080005.jpg"),
                    relative_posix_path="080005.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0, 5),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/080010.jpg"),
                    relative_posix_path="080010.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/080016.jpg"),
                    relative_posix_path="080016.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0, 16),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/080020.jpg"),
                    relative_posix_path="080020.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0, 20),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            CadenceAnalysis(
                capture_cadence=datetime.timedelta(seconds=5),
                cadence_is_configured=False,
                temporal_gaps=(),
            ),
            id="sub-cadence-intervals-never-form-a-gap",
        ),
    ],
)
def test_analyze_cadence_and_gaps_keeps_sub_cadence_intervals(
    sorted_records: tuple[SourceImageRecord, ...],
    expected_analysis: CadenceAnalysis,
) -> None:
    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=None,
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
    )

    assert analysis == expected_analysis
    # A sub-cadence interval must neither drop nor reorder a retained Source Image.
    assert sort_source_images(sorted_records) == sorted_records


@pytest.mark.parametrize(
    ("sorted_records", "expected_gaps"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0810.jpg"),
                    relative_posix_path="0810.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1000.jpg"),
                    relative_posix_path="1000.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 10, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1200.jpg"),
                    relative_posix_path="1200.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                    next_local_time=datetime.datetime(2024, 5, 1, 10, 0),
                    skipped_duration=datetime.timedelta(hours=1, minutes=50),
                ),
                TemporalGap(
                    before_index=4,
                    previous_local_time=datetime.datetime(2024, 5, 1, 10, 0),
                    next_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    skipped_duration=datetime.timedelta(hours=2),
                ),
            ),
            id="middle-and-last-gap-use-following-frame-index",
        ),
    ],
)
def test_analyze_cadence_and_gaps_numbers_gaps_by_following_frame(
    sorted_records: tuple[SourceImageRecord, ...],
    expected_gaps: tuple[TemporalGap, ...],
) -> None:
    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=datetime.timedelta(minutes=10),
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
    )

    assert analysis.temporal_gaps == expected_gaps


@pytest.mark.parametrize(
    ("sorted_records", "schedule_intervals"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0810.jpg"),
                    relative_posix_path="0810.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0820.jpg"),
                    relative_posix_path="0820.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 20),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0830.jpg"),
                    relative_posix_path="0830.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0840.jpg"),
                    relative_posix_path="0840.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 40),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            DAILY_0800_0900_INTERVALS,
            id="continuous-single-day-capture",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/day1-0820.jpg"),
                    relative_posix_path="day1-0820.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 20),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/day1-0830.jpg"),
                    relative_posix_path="day1-0830.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/day1-0840.jpg"),
                    relative_posix_path="day1-0840.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 40),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/day1-0850.jpg"),
                    relative_posix_path="day1-0850.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 50),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/day2-0800.jpg"),
                    relative_posix_path="day2-0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 7, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/day2-0810.jpg"),
                    relative_posix_path="day2-0810.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 7, 8, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/day2-0820.jpg"),
                    relative_posix_path="day2-0820.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 7, 8, 20),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/day2-0830.jpg"),
                    relative_posix_path="day2-0830.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 7, 8, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/day2-0840.jpg"),
                    relative_posix_path="day2-0840.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 7, 8, 40),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/day2-0850.jpg"),
                    relative_posix_path="day2-0850.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 7, 8, 50),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            DAILY_0800_0900_INTERVALS,
            id="multi-day-capture-with-overnight-pauses",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/overnight-1750.jpg"),
                    relative_posix_path="overnight-1750.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 17, 50),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/overnight-0800.jpg"),
                    relative_posix_path="overnight-0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 7, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            DAILY_0800_1800_INTERVALS,
            id="lone-overnight-straddle-infers-the-active-tail-not-the-wall-clock-span",
        ),
    ],
)
def test_analyze_cadence_and_gaps_infers_cadence_from_active_schedule(
    sorted_records: tuple[SourceImageRecord, ...],
    schedule_intervals: tuple[tuple[int, int], ...],
) -> None:
    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=None,
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
        schedule=WeeklySchedule(intervals=schedule_intervals),
    )

    assert analysis == CadenceAnalysis(
        capture_cadence=datetime.timedelta(minutes=10),
        cadence_is_configured=False,
        temporal_gaps=(),
    )


@pytest.mark.parametrize(
    ("sorted_records", "schedule_intervals", "expected_gaps"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0850.jpg"),
                    relative_posix_path="0850.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 8, 50),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0900.jpg"),
                    relative_posix_path="0900.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1100.jpg"),
                    relative_posix_path="1100.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 11, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1110.jpg"),
                    relative_posix_path="1110.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 11, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1120.jpg"),
                    relative_posix_path="1120.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 11, 20),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            DAILY_0800_1800_INTERVALS,
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                    next_local_time=datetime.datetime(2024, 5, 6, 11, 0),
                    skipped_duration=datetime.timedelta(hours=2),
                ),
            ),
            id="daytime-outage-inside-the-window",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/1710.jpg"),
                    relative_posix_path="1710.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 17, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/1720.jpg"),
                    relative_posix_path="1720.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 6, 17, 20),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/next-0900.jpg"),
                    relative_posix_path="next-0900.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 7, 9, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/next-0910.jpg"),
                    relative_posix_path="next-0910.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 7, 9, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            DAILY_0800_1800_INTERVALS,
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2024, 5, 6, 17, 20),
                    next_local_time=datetime.datetime(2024, 5, 7, 9, 0),
                    skipped_duration=datetime.timedelta(hours=15, minutes=40),
                ),
            ),
            id="gap-spanning-an-excluded-night-keeps-its-wall-clock-duration",
        ),
    ],
)
def test_analyze_cadence_and_gaps_records_wall_clock_skipped_duration(
    sorted_records: tuple[SourceImageRecord, ...],
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_gaps: tuple[TemporalGap, ...],
) -> None:
    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=None,
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
        schedule=WeeklySchedule(intervals=schedule_intervals),
    )

    assert analysis.temporal_gaps == expected_gaps


def test_analyze_cadence_and_gaps_stitches_an_excluded_night_without_a_gap() -> None:
    sorted_records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/day1-1740.jpg"),
            relative_posix_path="day1-1740.jpg",
            capture_local_time=datetime.datetime(2024, 5, 6, 17, 40),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/day1-1750.jpg"),
            relative_posix_path="day1-1750.jpg",
            capture_local_time=datetime.datetime(2024, 5, 6, 17, 50),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/day2-0800.jpg"),
            relative_posix_path="day2-0800.jpg",
            capture_local_time=datetime.datetime(2024, 5, 7, 8, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/day2-0810.jpg"),
            relative_posix_path="day2-0810.jpg",
            capture_local_time=datetime.datetime(2024, 5, 7, 8, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
    )

    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=datetime.timedelta(minutes=10),
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
        schedule=WeeklySchedule(intervals=DAILY_0800_1800_INTERVALS),
    )

    assert compute_pair_elapsed(sorted_records[1], sorted_records[2]) == datetime.timedelta(
        hours=14, minutes=10
    )
    assert analysis.temporal_gaps == ()


def test_analyze_cadence_and_gaps_measures_dst_fold_pair_by_true_instant() -> None:
    sorted_records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/fold-0230.jpg"),
            relative_posix_path="fold-0230.jpg",
            capture_local_time=datetime.datetime(2024, 10, 27, 2, 30),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            capture_offset=datetime.timedelta(hours=2),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/fold-0210.jpg"),
            relative_posix_path="fold-0210.jpg",
            capture_local_time=datetime.datetime(2024, 10, 27, 2, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            capture_offset=datetime.timedelta(hours=1),
        ),
    )

    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=None,
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
        schedule=WeeklySchedule(intervals=DAILY_0000_0600_INTERVALS),
    )

    assert analysis == CadenceAnalysis(
        capture_cadence=datetime.timedelta(minutes=40),
        cadence_is_configured=False,
        temporal_gaps=(),
    )


def test_analyze_cadence_and_gaps_rejects_zero_active_cadence_in_slate_mode() -> None:
    sorted_records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/1900.jpg"),
            relative_posix_path="1900.jpg",
            capture_local_time=datetime.datetime(2024, 5, 6, 19, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/2000.jpg"),
            relative_posix_path="2000.jpg",
            capture_local_time=datetime.datetime(2024, 5, 6, 20, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/2100.jpg"),
            relative_posix_path="2100.jpg",
            capture_local_time=datetime.datetime(2024, 5, 6, 21, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
    )

    with pytest.raises(CadenceInferenceError, match="cannot infer a positive Capture Cadence"):
        analyze_cadence_and_gaps(
            sorted_records,
            configured_cadence=None,
            gap_multiplier=1.5,
            gap_mode=GapMode.SLATE,
            schedule=WeeklySchedule(intervals=DAILY_0800_1800_INTERVALS),
        )


def test_analyze_cadence_and_gaps_warns_when_no_active_time_remains(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    sorted_records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/1900.jpg"),
            relative_posix_path="1900.jpg",
            capture_local_time=datetime.datetime(2024, 5, 6, 19, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/2000.jpg"),
            relative_posix_path="2000.jpg",
            capture_local_time=datetime.datetime(2024, 5, 6, 20, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
    )

    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=None,
        gap_multiplier=1.5,
        gap_mode=GapMode.NONE,
        schedule=WeeklySchedule(intervals=DAILY_0800_1800_INTERVALS),
    )

    assert analysis == CadenceAnalysis(
        capture_cadence=None,
        cadence_is_configured=False,
        temporal_gaps=(),
    )
    assert [record.getMessage() for record in caplog.records] == [
        "cannot infer a positive Capture Cadence; continuing without Temporal Gap detection",
    ]


@pytest.mark.parametrize(
    ("sorted_records", "expected_message_pattern"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800b.jpg"),
                    relative_posix_path="0800b.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800c.jpg"),
                    relative_posix_path="0800c.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            "cannot infer a positive Capture Cadence",
            id="identical-capture-timestamps",
        ),
    ],
)
def test_analyze_cadence_and_gaps_rejects_unmeasurable_cadence_in_slate_mode(
    sorted_records: tuple[SourceImageRecord, ...],
    expected_message_pattern: str,
) -> None:
    with pytest.raises(CadenceInferenceError, match=expected_message_pattern):
        analyze_cadence_and_gaps(
            sorted_records,
            configured_cadence=None,
            gap_multiplier=1.5,
            gap_mode=GapMode.SLATE,
        )


def test_analyze_cadence_and_gaps_warns_and_returns_no_cadence_in_none_mode(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    sorted_records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/0800.jpg"),
            relative_posix_path="0800.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0800b.jpg"),
            relative_posix_path="0800b.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
    )

    analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=None,
        gap_multiplier=1.5,
        gap_mode=GapMode.NONE,
    )

    assert analysis == CadenceAnalysis(
        capture_cadence=None,
        cadence_is_configured=False,
        temporal_gaps=(),
    )
    assert [record.getMessage() for record in caplog.records] == [
        "cannot infer a positive Capture Cadence; continuing without Temporal Gap detection",
    ]


def test_analyze_cadence_and_gaps_rejects_fewer_than_two_records() -> None:
    sorted_records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/0800.jpg"),
            relative_posix_path="0800.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
    )

    with pytest.raises(
        InsufficientSequenceError, match="at least 2 valid Source Images are required"
    ):
        analyze_cadence_and_gaps(
            sorted_records,
            configured_cadence=datetime.timedelta(hours=1),
            gap_multiplier=1.5,
            gap_mode=GapMode.SLATE,
        )


@pytest.mark.parametrize(
    ("gap_mode", "gap_slate_seconds", "fps", "expected"),
    [
        pytest.param(GapMode.SLATE, 2.0, 10.0, 20, id="two-seconds-at-ten-fps"),
        pytest.param(GapMode.SLATE, 0.375, 10.0, 4, id="fractional-product-rounds"),
        pytest.param(GapMode.SLATE, 0.04, 10.0, 1, id="tiny-product-floors-at-one-frame"),
        pytest.param(GapMode.NONE, 2.0, 10.0, 0, id="none-mode-emits-no-slate-frames"),
    ],
)
def test_compute_slate_frames_per_gap(
    gap_mode: GapMode,
    gap_slate_seconds: float,
    fps: float,
    expected: int,
) -> None:
    assert compute_slate_frames_per_gap(gap_mode, gap_slate_seconds, fps) == expected
