"""Verify aspect-ratio grouping and output dimension resolution."""

import datetime
import logging
import pathlib

import pytest

import i2v._dimensions
from i2v._dimensions import resolve_aspect_and_dimensions
from i2v._errors import AspectMismatchError
from i2v._models import (
    AspectMismatchPolicy,
    DimensionPlan,
    FrameDimensions,
    ResolutionPreset,
    ResolutionSpec,
    SourceImageRecord,
)


def messages_at_level(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    """Return the formatted messages of every captured record at one log level."""
    return [record.getMessage() for record in caplog.records if record.levelno == level]


@pytest.mark.parametrize(
    ("records", "resolution_spec", "expected_plan"),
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
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3000, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1080, height=720),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset(),
            ),
            id="landscape-3x2-720p-shrinks-to-1080x720",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=2000, height=3000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=4000, height=6000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=720, height=1080),
                dominant_aspect_ratio=0.6666666666666666,
                target_aspect_ratio=0.6666666666666666,
                mismatched_indices=frozenset(),
            ),
            id="portrait-2x3-720p-shrinks-to-720x1080",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1000, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=2000, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=720, height=720),
                dominant_aspect_ratio=1.0,
                target_aspect_ratio=1.0,
                mismatched_indices=frozenset(),
            ),
            id="square-1x1-720p-shrinks-to-720x720",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3840, height=1600),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1920, height=800),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P1080),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1920, height=800),
                dominant_aspect_ratio=2.4,
                target_aspect_ratio=2.4,
                mismatched_indices=frozenset(),
            ),
            id="panorama-12x5-1080p-shrinks-to-1920x800",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=640, height=480),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=320, height=240),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P1080),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=640, height=480),
                dominant_aspect_ratio=1.3333333333333333,
                target_aspect_ratio=1.3333333333333333,
                mismatched_indices=frozenset(),
            ),
            id="small-4x3-1080p-never-upscales-beyond-640x480",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3000, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1080, height=720),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset(),
            ),
            id="3x2-720p-uses-short-edge-budget-not-long-edge-1280x853",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P1440),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=2160, height=1440),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset(),
            ),
            id="3x2-1440p-shrinks-to-2160x1440",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P4K),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=3240, height=2160),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset(),
            ),
            id="3x2-4k-shrinks-to-3240x2160",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3000, height=1000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P4K),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=3000, height=1000),
                dominant_aspect_ratio=3.0,
                target_aspect_ratio=3.0,
                mismatched_indices=frozenset(),
            ),
            id="panorama-3x1-4k-never-upscales-beyond-3000x1000",
        ),
    ],
)
def test_resolve_named_preset_dimensions(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(records, resolution_spec, AspectMismatchPolicy.PAD)

    assert actual_plan == expected_plan


@pytest.mark.parametrize(
    ("records", "resolution_spec", "expected_plan"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1501, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=3016, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1080, height=720),
                dominant_aspect_ratio=1.501,
                target_aspect_ratio=1.501,
                mismatched_indices=frozenset(),
            ),
            id="1.501-joins-the-1.5-anchor-and-1.508-starts-its-own-group",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3016, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3014, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=3000, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1086, height=720),
                dominant_aspect_ratio=1.508,
                target_aspect_ratio=1.508,
                mismatched_indices=frozenset({2}),
            ),
            id="1.507-joins-the-1.508-anchor-while-1.5-splits-off",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1501, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=3015, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1086, height=720),
                dominant_aspect_ratio=1.5075,
                target_aspect_ratio=1.5075,
                mismatched_indices=frozenset(),
            ),
            id="exactly-0.5%-boundary-merges-under-exact-integer-arithmetic",
        ),
    ],
)
def test_group_aspect_ratios_by_relative_tolerance(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(records, resolution_spec, AspectMismatchPolicy.PAD)

    assert actual_plan == expected_plan


@pytest.mark.parametrize("mismatch_policy", [AspectMismatchPolicy.PAD, AspectMismatchPolicy.FAIL])
@pytest.mark.parametrize(
    ("records", "expected_dominant_aspect_ratio"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3015, height=2000),
                ),
            ),
            1.5075,
            id="3x2-then-exactly-0.5%-wider-3x2",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3015, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
            ),
            1.5075,
            id="exactly-0.5%-wider-3x2-then-3x2",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=200, height=300),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=201, height=300),
                ),
            ),
            0.67,
            id="portrait-2x3-then-exactly-0.5%-wider-2x3",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=201, height=300),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=200, height=300),
                ),
            ),
            0.67,
            id="portrait-exactly-0.5%-wider-2x3-then-2x3",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3000, height=300),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3015, height=300),
                ),
            ),
            10.05,
            id="panorama-10x1-then-exactly-0.5%-wider-10x1",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3015, height=300),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3000, height=300),
                ),
            ),
            10.05,
            id="panorama-exactly-0.5%-wider-10x1-then-10x1",
        ),
    ],
)
def test_merge_exact_tolerance_boundary_pairs(
    records: tuple[SourceImageRecord, ...],
    expected_dominant_aspect_ratio: float,
    mismatch_policy: AspectMismatchPolicy,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(
        records,
        ResolutionSpec(preset=ResolutionPreset.P720),
        mismatch_policy,
    )

    assert actual_plan.mismatched_indices == frozenset()
    assert actual_plan.dominant_aspect_ratio == expected_dominant_aspect_ratio


@pytest.mark.parametrize(
    ("records", "expected_plan"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3016, height=2000),
                ),
            ),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1086, height=720),
                dominant_aspect_ratio=1.508,
                target_aspect_ratio=1.508,
                mismatched_indices=frozenset({0}),
            ),
            id="3x2-then-just-past-0.5%-wider-3x2-splits-off",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3016, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
            ),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1086, height=720),
                dominant_aspect_ratio=1.508,
                target_aspect_ratio=1.508,
                mismatched_indices=frozenset({1}),
            ),
            id="just-past-0.5%-wider-3x2-then-3x2-splits-off",
        ),
    ],
)
def test_split_dominant_group_beyond_exact_tolerance(
    records: tuple[SourceImageRecord, ...],
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(
        records,
        ResolutionSpec(preset=ResolutionPreset.P720),
        AspectMismatchPolicy.PAD,
    )

    assert actual_plan == expected_plan


@pytest.mark.parametrize(
    ("records", "resolution_spec", "expected_debug_messages", "expected_warning_messages"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=2000, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0803.jpg"),
                    relative_posix_path="0803.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 3),
                    oriented_dimensions=FrameDimensions(width=1000, height=1500),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            [
                "aspect-ratio group 2000x2000: 0801.jpg (2000x2000)",
                "aspect-ratio group 1000x1500: 0803.jpg (1000x1500)",
            ],
            [
                "Source Images deviating from the target aspect ratio 1.5000 "
                "by more than 0.5% in aspect-ratio group 2000x2000: 1",
                "Source Images deviating from the target aspect ratio 1.5000 "
                "by more than 0.5% in aspect-ratio group 1000x1500: 1",
            ],
            id="named-preset-warns-once-per-non-target-group",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=2000, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0803.jpg"),
                    relative_posix_path="0803.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 3),
                    oriented_dimensions=FrameDimensions(width=1000, height=1500),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.ORIGINAL),
            [
                "aspect-ratio group 2000x2000: 0801.jpg (2000x2000)",
                "aspect-ratio group 1000x1500: 0803.jpg (1000x1500)",
            ],
            [
                "Source Images deviating from the target aspect ratio 1.5000 "
                "by more than 0.5% in aspect-ratio group 2000x2000: 1",
                "Source Images deviating from the target aspect ratio 1.5000 "
                "by more than 0.5% in aspect-ratio group 1000x1500: 1",
            ],
            id="original-resolution-warns-once-per-non-target-group",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1000, height=1500),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1000, height=1500),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=1000, height=1500),
                ),
            ),
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=1000, height=690)),
            [
                "aspect-ratio group 1000x1500: 0800.jpg (1000x1500)",
                "aspect-ratio group 1000x1500: 0801.jpg (1000x1500)",
                "aspect-ratio group 1000x1500: 0802.jpg (1000x1500)",
            ],
            [
                "Source Images deviating from the target aspect ratio 1.4493 "
                "by more than 0.5% in aspect-ratio group 1000x1500: 3",
            ],
            id="explicit-canvas-mismatching-the-dominant-group-warns-once",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0803.jpg"),
                    relative_posix_path="0803.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 3),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0804.jpg"),
                    relative_posix_path="0804.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 4),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0805.jpg"),
                    relative_posix_path="0805.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 5),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0806.jpg"),
                    relative_posix_path="0806.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 6),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0807.jpg"),
                    relative_posix_path="0807.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 7),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0808.jpg"),
                    relative_posix_path="0808.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 8),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0809.jpg"),
                    relative_posix_path="0809.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 9),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0810.jpg"),
                    relative_posix_path="0810.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                    oriented_dimensions=FrameDimensions(width=2000, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0811.jpg"),
                    relative_posix_path="0811.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 11),
                    oriented_dimensions=FrameDimensions(width=1000, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0812.jpg"),
                    relative_posix_path="0812.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 12),
                    oriented_dimensions=FrameDimensions(width=3000, height=3000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0813.jpg"),
                    relative_posix_path="0813.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 13),
                    oriented_dimensions=FrameDimensions(width=1000, height=1500),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0814.jpg"),
                    relative_posix_path="0814.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 14),
                    oriented_dimensions=FrameDimensions(width=1200, height=1800),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            [
                "aspect-ratio group 3000x3000: 0810.jpg (2000x2000)",
                "aspect-ratio group 3000x3000: 0811.jpg (1000x1000)",
                "aspect-ratio group 3000x3000: 0812.jpg (3000x3000)",
                "aspect-ratio group 1200x1800: 0813.jpg (1000x1500)",
                "aspect-ratio group 1200x1800: 0814.jpg (1200x1800)",
            ],
            [
                "Source Images deviating from the target aspect ratio 1.5000 "
                "by more than 0.5% in aspect-ratio group 3000x3000: 3",
                "Source Images deviating from the target aspect ratio 1.5000 "
                "by more than 0.5% in aspect-ratio group 1200x1800: 2",
            ],
            id="two-non-target-groups-warn-once-each",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1000, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=996, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=1003, height=1000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            [
                "aspect-ratio group 996x1000: 0801.jpg (996x1000)",
            ],
            [
                "Source Images deviating from the target aspect ratio 1.0030 "
                "by more than 0.5% in aspect-ratio group 996x1000: 1",
            ],
            id="dominant-group-preset-straddle-names-the-padded-996x1000-frame",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3015, height=2000),
                ),
            ),
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=1510, height=1000)),
            [
                "aspect-ratio group 1500x1000: 0800.jpg (1500x1000)",
            ],
            [
                "Source Images deviating from the target aspect ratio 1.5100 "
                "by more than 0.5% in aspect-ratio group 1500x1000: 1",
            ],
            id="explicit-canvas-straddle-names-the-padded-1500x1000-frame",
        ),
    ],
)
def test_emit_one_warning_per_non_target_aspect_ratio_group(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    expected_debug_messages: list[str],
    expected_warning_messages: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG, logger=i2v._dimensions.__name__):
        actual_plan = resolve_aspect_and_dimensions(
            records,
            resolution_spec,
            AspectMismatchPolicy.PAD,
        )

    assert len(actual_plan.mismatched_indices) == len(expected_debug_messages)
    assert messages_at_level(caplog, logging.DEBUG) == expected_debug_messages
    assert messages_at_level(caplog, logging.WARNING) == expected_warning_messages


@pytest.mark.parametrize(
    ("records", "resolution_spec", "mismatch_policy"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=2000, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=1000, height=1500),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            AspectMismatchPolicy.CROP,
            id="crop-policy-logs-nothing",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3015, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            AspectMismatchPolicy.PAD,
            id="pad-policy-logs-nothing-without-a-mismatch",
        ),
    ],
)
def test_log_nothing_without_a_padded_mismatch(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    mismatch_policy: AspectMismatchPolicy,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG, logger=i2v._dimensions.__name__):
        resolve_aspect_and_dimensions(records, resolution_spec, mismatch_policy)

    assert messages_at_level(caplog, logging.DEBUG) == []
    assert messages_at_level(caplog, logging.WARNING) == []


@pytest.mark.parametrize(
    ("records", "resolution_spec", "expected_plan"),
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
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3000, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=2000, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0803.jpg"),
                    relative_posix_path="0803.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 3),
                    oriented_dimensions=FrameDimensions(width=3000, height=1500),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1080, height=720),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset({2, 3}),
            ),
            id="equal-counts-break-by-largest-single-pixel-area",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=2500, height=600),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1080, height=720),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset({1}),
            ),
            id="equal-counts-and-equal-areas-break-by-earliest-index",
        ),
    ],
)
def test_break_dominant_group_ties(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(records, resolution_spec, AspectMismatchPolicy.PAD)

    assert actual_plan == expected_plan


@pytest.mark.parametrize(
    ("records", "resolution_spec", "expected_plan"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3000, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=1507, height=1000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.ORIGINAL),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=3000, height=2000),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset(),
            ),
            id="largest-area-member-supplies-the-original-ceiling",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=2000, height=2001),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=2001, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.ORIGINAL),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=2000, height=2000),
                dominant_aspect_ratio=0.9995002498750625,
                target_aspect_ratio=0.9995002498750625,
                mismatched_indices=frozenset(),
            ),
            id="equal-area-representatives-break-by-earliest-index",
        ),
    ],
)
def test_select_dominant_group_representative(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(records, resolution_spec, AspectMismatchPolicy.PAD)

    assert actual_plan == expected_plan


@pytest.mark.parametrize(
    ("records", "resolution_spec", "expected_plan"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1001),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1200, height=800),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.ORIGINAL),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1500, height=1000),
                dominant_aspect_ratio=1.4985014985014986,
                target_aspect_ratio=1.4985014985014986,
                mismatched_indices=frozenset(),
            ),
            id="odd-1001-height-rounds-down-to-the-even-1000",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1203),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.ORIGINAL),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1500, height=1204),
                dominant_aspect_ratio=1.2468827930174564,
                target_aspect_ratio=1.2468827930174564,
                mismatched_indices=frozenset(),
            ),
            id="odd-1203-height-rounds-up-to-the-even-1204",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3000, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.ORIGINAL),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=3000, height=2000),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset(),
            ),
            id="even-dimensions-stay-unchanged",
        ),
    ],
)
def test_round_original_dimensions_to_even_pixels(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(records, resolution_spec, AspectMismatchPolicy.PAD)

    assert actual_plan == expected_plan


@pytest.mark.parametrize(
    ("records", "resolution_spec", "expected_plan"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1, height=1),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.ORIGINAL),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=2, height=2),
                dominant_aspect_ratio=1.0,
                target_aspect_ratio=1.0,
                mismatched_indices=frozenset(),
            ),
            id="original-1x1-clamps-both-edges-to-the-2x2-minimum",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1, height=4),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.ORIGINAL),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=2, height=4),
                dominant_aspect_ratio=0.25,
                target_aspect_ratio=0.25,
                mismatched_indices=frozenset(),
            ),
            id="original-1x4-clamps-only-the-sub-2-width",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=3, height=1),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=4, height=2),
                dominant_aspect_ratio=3.0,
                target_aspect_ratio=3.0,
                mismatched_indices=frozenset(),
            ),
            id="720p-3x1-clamps-the-1-px-height-after-the-no-upscale-ceiling",
        ),
    ],
)
def test_clamp_tiny_canvases_to_the_minimum_even_edge(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(records, resolution_spec, AspectMismatchPolicy.PAD)

    assert actual_plan == expected_plan


@pytest.mark.parametrize(
    ("records", "resolution_spec", "expected_plan"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1200, height=800),
                ),
            ),
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=1500, height=1000)),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1500, height=1000),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset(),
            ),
            id="explicit-canvas-matching-the-dominant-ratio-flags-nothing",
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
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3000, height=2000),
                ),
            ),
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=1000, height=690)),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1000, height=690),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.4492753623188406,
                mismatched_indices=frozenset({0, 1}),
            ),
            id="explicit-canvas-flags-ratios-a-720p-preset-would-accept",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1507, height=1000),
                ),
            ),
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=1000, height=668)),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1000, height=668),
                dominant_aspect_ratio=1.507,
                target_aspect_ratio=1.4970059880239521,
                mismatched_indices=frozenset({1}),
            ),
            id="explicit-canvas-flags-only-the-member-outside-its-own-tolerance",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1507, height=1000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1086, height=720),
                dominant_aspect_ratio=1.507,
                target_aspect_ratio=1.507,
                mismatched_indices=frozenset(),
            ),
            id="the-same-sequence-under-720p-accepts-every-member",
        ),
    ],
)
def test_resolve_explicit_dimensions(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(records, resolution_spec, AspectMismatchPolicy.PAD)

    assert actual_plan == expected_plan


@pytest.mark.parametrize(
    ("records", "resolution_spec", "expected_plan"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1000, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0802.jpg"),
                    relative_posix_path="0802.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 2),
                    oriented_dimensions=FrameDimensions(width=2000, height=2000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0803.jpg"),
                    relative_posix_path="0803.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 3),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1080, height=720),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset({0, 2}),
            ),
            id="first-and-third-records-are-reported-as-0-and-2",
        ),
    ],
)
def test_report_mismatched_indices_zero_based(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(records, resolution_spec, AspectMismatchPolicy.PAD)

    assert actual_plan == expected_plan


@pytest.mark.parametrize(
    ("records", "resolution_spec", "mismatch_policy", "expected_message_pattern"),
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
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=1000, height=1000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            AspectMismatchPolicy.FAIL,
            (
                r"Source Images deviating from the target aspect ratio 1\.5000 "
                r"by more than 0\.5%: 1; "
            ),
            id="one-deviating-source-image-aborts-the-run",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1500, height=1000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3000, height=2000),
                ),
            ),
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=1000, height=690)),
            AspectMismatchPolicy.FAIL,
            (
                r"Source Images deviating from the target aspect ratio 1\.4493 "
                r"by more than 0\.5%: 2; "
            ),
            id="explicit-canvas-outside-the-tolerance-aborts-every-member",
        ),
    ],
)
def test_raise_aspect_mismatch_under_fail_policy(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    mismatch_policy: AspectMismatchPolicy,
    expected_message_pattern: str,
) -> None:
    with pytest.raises(AspectMismatchError, match=expected_message_pattern):
        resolve_aspect_and_dimensions(records, resolution_spec, mismatch_policy)


@pytest.mark.parametrize(
    ("records", "resolution_spec"),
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
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=3000, height=2000),
                ),
            ),
            ResolutionSpec(preset=ResolutionPreset.P720),
            id="all-records-inside-the-tolerance",
        ),
    ],
)
def test_accept_consistent_geometries_under_fail_policy(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(records, resolution_spec, AspectMismatchPolicy.FAIL)

    assert actual_plan.mismatched_indices == frozenset()


@pytest.mark.parametrize(
    ("records", "expected_plan"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                ),
            ),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1080, height=720),
                dominant_aspect_ratio=1.5,
                target_aspect_ratio=1.5,
                mismatched_indices=frozenset(),
            ),
            id="single-landscape-record",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=2000, height=3000),
                ),
            ),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=720, height=1080),
                dominant_aspect_ratio=0.6666666666666666,
                target_aspect_ratio=0.6666666666666666,
                mismatched_indices=frozenset(),
            ),
            id="single-portrait-record",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=1000, height=1000),
                ),
            ),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=720, height=720),
                dominant_aspect_ratio=1.0,
                target_aspect_ratio=1.0,
                mismatched_indices=frozenset(),
            ),
            id="single-square-record",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/0800.jpg"),
                    relative_posix_path="0800.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=4000, height=6000),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/0801.jpg"),
                    relative_posix_path="0801.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 1),
                    oriented_dimensions=FrameDimensions(width=2000, height=3000),
                ),
            ),
            DimensionPlan(
                output_dimensions=FrameDimensions(width=720, height=1080),
                dominant_aspect_ratio=0.6666666666666666,
                target_aspect_ratio=0.6666666666666666,
                mismatched_indices=frozenset(),
            ),
            id="two-record-portrait-sequence",
        ),
    ],
)
def test_resolve_minimal_sequences(
    records: tuple[SourceImageRecord, ...],
    expected_plan: DimensionPlan,
) -> None:
    actual_plan = resolve_aspect_and_dimensions(
        records,
        ResolutionSpec(preset=ResolutionPreset.P720),
        AspectMismatchPolicy.PAD,
    )

    assert actual_plan == expected_plan
