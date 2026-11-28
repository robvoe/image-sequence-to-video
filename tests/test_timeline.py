"""Verify chronological ordering, Capture Cadence inference, and Temporal Gap detection."""

import datetime
import logging
import pathlib

import pytest

from i2v._errors import CadenceInferenceError, InsufficientSequenceError
from i2v._models import CadenceAnalysis, FrameDimensions, GapMode, SourceImageRecord, TemporalGap
from i2v._timeline import (
    analyze_cadence_and_gaps,
    compute_pair_elapsed,
    compute_slate_frames_per_gap,
    sort_source_images,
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
    assert len(sort_source_images(sorted_records)) == 5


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
