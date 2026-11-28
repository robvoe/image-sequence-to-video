"""Verify aspect-ratio grouping and output dimension resolution."""

import datetime
import pathlib

import pytest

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
                output_dimensions=FrameDimensions(width=1080, height=720),
                dominant_aspect_ratio=1.501,
                target_aspect_ratio=1.501,
                mismatched_indices=frozenset(),
            ),
            id="exactly-0.5%-boundary-splits-off-under-float-arithmetic",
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
    ("records", "resolution_spec", "mismatch_policy"),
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
            id="one-deviating-source-image-aborts-the-run",
        ),
    ],
)
def test_raise_aspect_mismatch_under_fail_policy(
    records: tuple[SourceImageRecord, ...],
    resolution_spec: ResolutionSpec,
    mismatch_policy: AspectMismatchPolicy,
) -> None:
    with pytest.raises(
        AspectMismatchError,
        match=(
            r"Source Images deviating from the target aspect ratio 1\.5000 "
            r"by more than 0\.5%: 1; "
        ),
    ):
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
