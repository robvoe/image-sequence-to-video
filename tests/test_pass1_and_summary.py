"""Verify Pass 1 orchestration and the `--dry-run` sequence summary report."""

import dataclasses
import datetime
import pathlib

import PIL.ExifTags
import PIL.Image
import pytest

from i2v._errors import AspectMismatchError, InsufficientSequenceError, InvalidImageError
from i2v._models import (
    AspectMismatchPolicy,
    CadenceAnalysis,
    DimensionPlan,
    EncodingConfig,
    ExposureConfig,
    ExposurePlan,
    FrameDimensions,
    GapConfig,
    GapMode,
    Language,
    OutputConfig,
    OverlayConfig,
    RenderConfig,
    ResolutionPreset,
    ResolutionSpec,
    ScanConfig,
    SequencePlan,
    SourceImageRecord,
    TemporalGap,
)
from i2v._pass1 import run_pass1
from i2v._summary import format_sequence_summary

# Which fields the composition test pins: valid count, skipped count, cadence,
# configured flag, gap count, output canvas, exposure flag, slate frames, total
# frames, playback seconds, and the chronological relative path order.
EXPECTED_PLAN_FIELDS_TYPE = tuple[
    int,
    int,
    datetime.timedelta | None,
    bool,
    int,
    FrameDimensions,
    bool,
    int,
    int,
    float,
    tuple[str, ...],
]


@pytest.mark.parametrize(
    ("image_files", "raw_files", "render_config", "expected_plan_fields"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    40,
                    30,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    40,
                    30,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.JPG",
                    40,
                    30,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:20:00"},
                ),
            ),
            (),
            RenderConfig(scan=ScanConfig(input_dir=pathlib.Path("candidate-input"))),
            (
                3,
                0,
                datetime.timedelta(minutes=10),
                False,
                0,
                FrameDimensions(width=40, height=30),
                False,
                20,
                3,
                0.3,
                ("IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG"),
            ),
            id="clean-three-image-sequence",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 09:00:00"},
                ),
                (
                    "IMG_0004.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 09:10:00"},
                ),
            ),
            (),
            RenderConfig(scan=ScanConfig(input_dir=pathlib.Path("candidate-input"))),
            (
                4,
                0,
                datetime.timedelta(minutes=10),
                False,
                1,
                FrameDimensions(width=640, height=480),
                False,
                20,
                24,
                2.4,
                ("IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG", "IMG_0004.JPG"),
            ),
            id="temporal-gap-inserts-one-gap-slate",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 09:00:00"},
                ),
                (
                    "IMG_0004.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 09:10:00"},
                ),
            ),
            (),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("candidate-input")),
                gaps=GapConfig(gap_mode=GapMode.NONE),
            ),
            (
                4,
                0,
                datetime.timedelta(minutes=10),
                False,
                1,
                FrameDimensions(width=640, height=480),
                False,
                0,
                4,
                0.4,
                ("IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG", "IMG_0004.JPG"),
            ),
            id="gap-mode-none-reports-gap-without-slate-frames",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:20:00"},
                ),
            ),
            (("IMG_0004.JPG", b"corrupt image bytes"),),
            RenderConfig(
                scan=ScanConfig(
                    input_dir=pathlib.Path("candidate-input"),
                    skip_invalid=True,
                ),
            ),
            (
                3,
                1,
                datetime.timedelta(minutes=10),
                False,
                0,
                FrameDimensions(width=640, height=480),
                False,
                20,
                3,
                0.3,
                ("IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG"),
            ),
            id="skip-invalid-counts-one-corrupt-file",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:20:00"},
                ),
            ),
            (),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("candidate-input")),
                gaps=GapConfig(configured_cadence=datetime.timedelta(minutes=5)),
            ),
            (
                2,
                0,
                datetime.timedelta(minutes=5),
                True,
                1,
                FrameDimensions(width=640, height=480),
                False,
                20,
                22,
                2.2,
                ("IMG_0001.JPG", "IMG_0002.JPG"),
            ),
            id="configured-cadence-overrides-inference",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    40,
                    30,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00", 0x829A: 0.01, 0x829D: 2.8, 0x8827: 100},
                ),
                (
                    "IMG_0002.JPG",
                    40,
                    30,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00", 0x829A: 0.005, 0x829D: 4.0, 0x8827: 400},
                ),
                (
                    "IMG_0003.JPG",
                    40,
                    30,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:20:00", 0x829A: 0.02, 0x829D: 2.0, 0x8827: 200},
                ),
            ),
            (),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("candidate-input")),
                exposure=ExposureConfig(normalize_exposure=True),
            ),
            (
                3,
                0,
                datetime.timedelta(minutes=10),
                False,
                0,
                FrameDimensions(width=40, height=30),
                True,
                20,
                3,
                0.3,
                ("IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG"),
            ),
            id="normalize-exposure-enables-exposure-plan",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
            ),
            (),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("candidate-input")),
                gaps=GapConfig(gap_mode=GapMode.NONE),
            ),
            (
                2,
                0,
                None,
                False,
                0,
                FrameDimensions(width=640, height=480),
                False,
                0,
                2,
                0.2,
                ("IMG_0001.JPG", "IMG_0002.JPG"),
            ),
            id="unmeasurable-cadence-keeps-sequence-under-gap-mode-none",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    40,
                    30,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:20:00"},
                ),
                (
                    "IMG_0002.JPG",
                    40,
                    30,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.JPG",
                    40,
                    30,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
            ),
            (),
            RenderConfig(scan=ScanConfig(input_dir=pathlib.Path("candidate-input"))),
            (
                3,
                0,
                datetime.timedelta(minutes=10),
                False,
                0,
                FrameDimensions(width=40, height=30),
                False,
                20,
                3,
                0.3,
                ("IMG_0003.JPG", "IMG_0002.JPG", "IMG_0001.JPG"),
            ),
            id="capture-time-order-overrides-lexical-filename-order",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 09:00:00"},
                ),
                (
                    "IMG_0004.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 09:10:00"},
                ),
            ),
            (),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("candidate-input")),
                gaps=GapConfig(gap_slate_seconds=0.35),
            ),
            (
                4,
                0,
                datetime.timedelta(minutes=10),
                False,
                1,
                FrameDimensions(width=640, height=480),
                False,
                4,
                8,
                0.8,
                ("IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG", "IMG_0004.JPG"),
            ),
            id="non-default-gap-slate-seconds-rounds-to-four-frames",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 09:00:00"},
                ),
                (
                    "IMG_0004.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 09:10:00"},
                ),
            ),
            (),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("candidate-input")),
                output=OutputConfig(encoding=EncodingConfig(fps=3.0)),
            ),
            (
                4,
                0,
                datetime.timedelta(minutes=10),
                False,
                1,
                FrameDimensions(width=640, height=480),
                False,
                6,
                10,
                3.3333333333333335,
                ("IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG", "IMG_0004.JPG"),
            ),
            id="non-default-fps-rounds-two-second-slate-to-six-frames",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    1920,
                    1440,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    1920,
                    1440,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.JPG",
                    1920,
                    1440,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:20:00"},
                ),
            ),
            (),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("candidate-input")),
                output=OutputConfig(
                    resolution_spec=ResolutionSpec(preset=ResolutionPreset.P1080),
                ),
            ),
            (
                3,
                0,
                datetime.timedelta(minutes=10),
                False,
                0,
                FrameDimensions(width=1440, height=1080),
                False,
                20,
                3,
                0.3,
                ("IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG"),
            ),
            id="p1080-preset-resolves-beyond-the-seven-twenty-canvas",
        ),
    ],
)
def test_run_pass1_composes_the_sequence_plan(
    tmp_path: pathlib.Path,
    image_files: tuple[tuple[str, int, int, tuple[int, int, int], str, dict[int, object]], ...],
    raw_files: tuple[tuple[str, bytes], ...],
    render_config: RenderConfig,
    expected_plan_fields: EXPECTED_PLAN_FIELDS_TYPE,
) -> None:
    for relative_path, width, height, rgb_fill, image_format, exif_tags in image_files:
        image_path = tmp_path / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image = PIL.Image.new("RGB", (width, height), rgb_fill)
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(image_path, format=image_format, exif=exif.tobytes())
    for raw_relative_path, raw_bytes in raw_files:
        (tmp_path / raw_relative_path).write_bytes(raw_bytes)

    config = dataclasses.replace(
        render_config,
        scan=dataclasses.replace(render_config.scan, input_dir=tmp_path),
    )

    plan = run_pass1(config)

    assert (
        len(plan.sorted_records),
        plan.skipped_invalid_count,
        plan.cadence_analysis.capture_cadence,
        plan.cadence_analysis.cadence_is_configured,
        len(plan.cadence_analysis.temporal_gaps),
        plan.dimension_plan.output_dimensions,
        plan.exposure_plan.enabled,
        plan.slate_frames_per_gap,
        plan.total_video_frames,
        plan.playback_duration_seconds,
        tuple(record.relative_posix_path for record in plan.sorted_records),
    ) == expected_plan_fields
    assert len(plan.exposure_plan.frame_ev_shifts) == len(plan.sorted_records)
    assert len(plan.exposure_plan.frame_gains) == len(plan.sorted_records)


@pytest.mark.parametrize(
    ("image_files", "raw_files", "skip_invalid"),
    [
        pytest.param((), (), False, id="empty-directory"),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
            ),
            (),
            False,
            id="single-valid-image",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
            ),
            (("IMG_0002.JPG", b"corrupt image bytes"),),
            True,
            id="one-valid-image-plus-one-skipped-corrupt-file",
        ),
    ],
)
def test_run_pass1_rejects_fewer_than_two_valid_images(
    tmp_path: pathlib.Path,
    image_files: tuple[tuple[str, int, int, tuple[int, int, int], str, dict[int, object]], ...],
    raw_files: tuple[tuple[str, bytes], ...],
    skip_invalid: bool,
) -> None:
    for relative_path, width, height, rgb_fill, image_format, exif_tags in image_files:
        image_path = tmp_path / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image = PIL.Image.new("RGB", (width, height), rgb_fill)
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(image_path, format=image_format, exif=exif.tobytes())
    for raw_relative_path, raw_bytes in raw_files:
        (tmp_path / raw_relative_path).write_bytes(raw_bytes)

    config = RenderConfig(scan=ScanConfig(input_dir=tmp_path, skip_invalid=skip_invalid))

    with pytest.raises(InsufficientSequenceError, match="at least 2 valid Source Images"):
        run_pass1(config)


@pytest.mark.parametrize(
    ("image_files",),
    [
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    1920,
                    1440,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    1920,
                    1080,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.JPG",
                    1920,
                    1440,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:20:00"},
                ),
            ),
            id="sixteen-by-nine-frame-deviating-from-four-by-three-dominant",
        ),
    ],
)
def test_run_pass1_rejects_aspect_mismatch_under_fail_policy(
    tmp_path: pathlib.Path,
    image_files: tuple[tuple[str, int, int, tuple[int, int, int], str, dict[int, object]], ...],
) -> None:
    for relative_path, width, height, rgb_fill, image_format, exif_tags in image_files:
        image_path = tmp_path / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image = PIL.Image.new("RGB", (width, height), rgb_fill)
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(image_path, format=image_format, exif=exif.tobytes())

    config = RenderConfig(
        scan=ScanConfig(input_dir=tmp_path),
        output=OutputConfig(aspect_mismatch=AspectMismatchPolicy.FAIL),
    )

    with pytest.raises(AspectMismatchError, match="deviating from the target aspect ratio"):
        run_pass1(config)


@pytest.mark.parametrize(
    ("image_files", "raw_files", "expected_offending_relative_path"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    640,
                    480,
                    (10, 20, 30),
                    "JPEG",
                    {0x9003: "2024:05:01 08:00:00"},
                ),
            ),
            (("IMG_0002.JPG", b"corrupt image bytes"),),
            "IMG_0002.JPG",
            id="corrupt-file-fails-fast-without-skip-invalid",
        ),
    ],
)
def test_run_pass1_propagates_invalid_image_error_without_skip_invalid(
    tmp_path: pathlib.Path,
    image_files: tuple[tuple[str, int, int, tuple[int, int, int], str, dict[int, object]], ...],
    raw_files: tuple[tuple[str, bytes], ...],
    expected_offending_relative_path: str,
) -> None:
    for relative_path, width, height, rgb_fill, image_format, exif_tags in image_files:
        image_path = tmp_path / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image = PIL.Image.new("RGB", (width, height), rgb_fill)
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(image_path, format=image_format, exif=exif.tobytes())
    for raw_relative_path, raw_bytes in raw_files:
        (tmp_path / raw_relative_path).write_bytes(raw_bytes)

    config = RenderConfig(scan=ScanConfig(input_dir=tmp_path, skip_invalid=False))

    with pytest.raises(InvalidImageError) as error_info:
        run_pass1(config)

    assert error_info.value.offending_path == tmp_path / expected_offending_relative_path


@pytest.mark.parametrize(
    ("plan", "config", "expected_summary"),
    [
        pytest.param(
            SequencePlan(
                sorted_records=(
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0001.JPG"),
                        relative_posix_path="IMG_0001.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0002.JPG"),
                        relative_posix_path="IMG_0002.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0003.JPG"),
                        relative_posix_path="IMG_0003.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                ),
                skipped_invalid_count=0,
                cadence_analysis=CadenceAnalysis(
                    capture_cadence=datetime.timedelta(minutes=10),
                    cadence_is_configured=False,
                    temporal_gaps=(),
                ),
                dimension_plan=DimensionPlan(
                    output_dimensions=FrameDimensions(width=1280, height=720),
                    dominant_aspect_ratio=1.5,
                    target_aspect_ratio=1.5,
                    mismatched_indices=frozenset(),
                ),
                exposure_plan=ExposurePlan(
                    enabled=False,
                    reference_exposure_ev=None,
                    frame_ev_shifts=(0.0, 0.0, 0.0),
                    frame_gains=(1.0, 1.0, 1.0),
                    missing_exposure_count=0,
                    clamped_frame_count=0,
                    assumed_fixed_aperture=False,
                ),
                slate_frames_per_gap=20,
                total_video_frames=3,
                playback_duration_seconds=0.3,
            ),
            RenderConfig(scan=ScanConfig(input_dir=pathlib.Path("/photos"))),
            "\n".join(
                [
                    "Image Sequence: 3 Source Images, 0 skipped",
                    "Span: Wed 2024-05-01 08:00 -> Wed 2024-05-01 08:20",
                    "Capture Cadence: 10m (inferred)",
                    "Temporal Gaps: 0",
                    "Output Resolution: 1280x720, mismatched frames: 0",
                    "Exposure Normalization: disabled",
                    "Total Video Frames: 3",
                    "Playback Duration: 1s",
                ]
            ),
            id="clean-en-plan",
        ),
        pytest.param(
            SequencePlan(
                sorted_records=(
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0001.JPG"),
                        relative_posix_path="IMG_0001.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0002.JPG"),
                        relative_posix_path="IMG_0002.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0003.JPG"),
                        relative_posix_path="IMG_0003.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0004.JPG"),
                        relative_posix_path="IMG_0004.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 9, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0005.JPG"),
                        relative_posix_path="IMG_0005.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 9, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0006.JPG"),
                        relative_posix_path="IMG_0006.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 3, 9, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                ),
                skipped_invalid_count=0,
                cadence_analysis=CadenceAnalysis(
                    capture_cadence=datetime.timedelta(minutes=10),
                    cadence_is_configured=False,
                    temporal_gaps=(
                        TemporalGap(
                            before_index=3,
                            previous_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                            next_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                            skipped_duration=datetime.timedelta(minutes=50),
                        ),
                        TemporalGap(
                            before_index=6,
                            previous_local_time=datetime.datetime(2024, 5, 1, 9, 20),
                            next_local_time=datetime.datetime(2024, 5, 3, 9, 20),
                            skipped_duration=datetime.timedelta(days=2),
                        ),
                    ),
                ),
                dimension_plan=DimensionPlan(
                    output_dimensions=FrameDimensions(width=1920, height=1080),
                    dominant_aspect_ratio=1.5,
                    target_aspect_ratio=1.5,
                    mismatched_indices=frozenset({2, 4}),
                ),
                exposure_plan=ExposurePlan(
                    enabled=False,
                    reference_exposure_ev=None,
                    frame_ev_shifts=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    frame_gains=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
                    missing_exposure_count=0,
                    clamped_frame_count=0,
                    assumed_fixed_aperture=False,
                ),
                slate_frames_per_gap=20,
                total_video_frames=46,
                playback_duration_seconds=4.6,
            ),
            RenderConfig(scan=ScanConfig(input_dir=pathlib.Path("/photos"))),
            "\n".join(
                [
                    "Image Sequence: 6 Source Images, 0 skipped",
                    "Span: Wed 2024-05-01 08:00 -> Fri 2024-05-03 09:20",
                    "Capture Cadence: 10m (inferred)",
                    "Temporal Gaps: 2",
                    "  before frame 3: Wed 2024-05-01 08:10 -> Wed 2024-05-01 09:00, skipped 50m",
                    "  before frame 6: Wed 2024-05-01 09:20 -> Fri 2024-05-03 09:20, skipped 2d",
                    "Output Resolution: 1920x1080, mismatched frames: 2",
                    "Exposure Normalization: disabled",
                    "Total Video Frames: 46",
                    "Playback Duration: 5s",
                ]
            ),
            id="two-gaps-en-plan",
        ),
        pytest.param(
            SequencePlan(
                sorted_records=(
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0001.JPG"),
                        relative_posix_path="IMG_0001.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0002.JPG"),
                        relative_posix_path="IMG_0002.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0003.JPG"),
                        relative_posix_path="IMG_0003.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0004.JPG"),
                        relative_posix_path="IMG_0004.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 9, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0005.JPG"),
                        relative_posix_path="IMG_0005.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 9, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0006.JPG"),
                        relative_posix_path="IMG_0006.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 3, 9, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                ),
                skipped_invalid_count=0,
                cadence_analysis=CadenceAnalysis(
                    capture_cadence=datetime.timedelta(minutes=10),
                    cadence_is_configured=False,
                    temporal_gaps=(
                        TemporalGap(
                            before_index=3,
                            previous_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                            next_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                            skipped_duration=datetime.timedelta(minutes=50),
                        ),
                        TemporalGap(
                            before_index=6,
                            previous_local_time=datetime.datetime(2024, 5, 1, 9, 20),
                            next_local_time=datetime.datetime(2024, 5, 3, 9, 20),
                            skipped_duration=datetime.timedelta(days=2),
                        ),
                    ),
                ),
                dimension_plan=DimensionPlan(
                    output_dimensions=FrameDimensions(width=1920, height=1080),
                    dominant_aspect_ratio=1.5,
                    target_aspect_ratio=1.5,
                    mismatched_indices=frozenset({2, 4}),
                ),
                exposure_plan=ExposurePlan(
                    enabled=False,
                    reference_exposure_ev=None,
                    frame_ev_shifts=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    frame_gains=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
                    missing_exposure_count=0,
                    clamped_frame_count=0,
                    assumed_fixed_aperture=False,
                ),
                slate_frames_per_gap=20,
                total_video_frames=46,
                playback_duration_seconds=4.6,
            ),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("/photos")),
                overlays=OverlayConfig(language=Language.DE),
            ),
            "\n".join(
                [
                    "Image Sequence: 6 Source Images, 0 skipped",
                    "Span: Mi 01.05.2024 08:00 -> Fr 03.05.2024 09:20",
                    "Capture Cadence: 10m (inferred)",
                    "Temporal Gaps: 2",
                    "  before frame 3: Mi 01.05.2024 08:10 -> Mi 01.05.2024 09:00, skipped 50m",
                    "  before frame 6: Mi 01.05.2024 09:20 -> Fr 03.05.2024 09:20, skipped 2T",
                    "Output Resolution: 1920x1080, mismatched frames: 2",
                    "Exposure Normalization: disabled",
                    "Total Video Frames: 46",
                    "Playback Duration: 5s",
                ]
            ),
            id="two-gaps-de-plan",
        ),
        pytest.param(
            SequencePlan(
                sorted_records=(
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0001.JPG"),
                        relative_posix_path="IMG_0001.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                        oriented_dimensions=FrameDimensions(width=640, height=480),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0002.JPG"),
                        relative_posix_path="IMG_0002.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                        oriented_dimensions=FrameDimensions(width=640, height=480),
                    ),
                ),
                skipped_invalid_count=0,
                cadence_analysis=CadenceAnalysis(
                    capture_cadence=None,
                    cadence_is_configured=False,
                    temporal_gaps=(),
                ),
                dimension_plan=DimensionPlan(
                    output_dimensions=FrameDimensions(width=640, height=480),
                    dominant_aspect_ratio=1.3333333333333333,
                    target_aspect_ratio=1.3333333333333333,
                    mismatched_indices=frozenset(),
                ),
                exposure_plan=ExposurePlan(
                    enabled=False,
                    reference_exposure_ev=None,
                    frame_ev_shifts=(0.0, 0.0),
                    frame_gains=(1.0, 1.0),
                    missing_exposure_count=0,
                    clamped_frame_count=0,
                    assumed_fixed_aperture=False,
                ),
                slate_frames_per_gap=0,
                total_video_frames=2,
                playback_duration_seconds=0.2,
            ),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("/photos")),
                gaps=GapConfig(gap_mode=GapMode.NONE),
            ),
            "\n".join(
                [
                    "Image Sequence: 2 Source Images, 0 skipped",
                    "Span: Wed 2024-05-01 08:00 -> Wed 2024-05-01 08:00",
                    "Capture Cadence: unknown",
                    "Temporal Gaps: 0",
                    "Output Resolution: 640x480, mismatched frames: 0",
                    "Exposure Normalization: disabled",
                    "Total Video Frames: 2",
                    "Playback Duration: 1s",
                ]
            ),
            id="unmeasurable-cadence-reports-unknown",
        ),
        pytest.param(
            SequencePlan(
                sorted_records=(
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0001.JPG"),
                        relative_posix_path="IMG_0001.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0002.JPG"),
                        relative_posix_path="IMG_0002.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0003.JPG"),
                        relative_posix_path="IMG_0003.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                ),
                skipped_invalid_count=0,
                cadence_analysis=CadenceAnalysis(
                    capture_cadence=datetime.timedelta(minutes=10),
                    cadence_is_configured=False,
                    temporal_gaps=(),
                ),
                dimension_plan=DimensionPlan(
                    output_dimensions=FrameDimensions(width=1280, height=720),
                    dominant_aspect_ratio=1.5,
                    target_aspect_ratio=1.5,
                    mismatched_indices=frozenset(),
                ),
                exposure_plan=ExposurePlan(
                    enabled=True,
                    reference_exposure_ev=9.4,
                    frame_ev_shifts=(0.0, -1.5, 0.5),
                    frame_gains=(1.0, 0.3535533905932738, 1.4142135623730951),
                    missing_exposure_count=1,
                    clamped_frame_count=2,
                    assumed_fixed_aperture=True,
                ),
                slate_frames_per_gap=20,
                total_video_frames=3,
                playback_duration_seconds=0.3,
            ),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("/photos")),
                exposure=ExposureConfig(normalize_exposure=True, max_ev_shift=4.0),
            ),
            "\n".join(
                [
                    "Image Sequence: 3 Source Images, 0 skipped",
                    "Span: Wed 2024-05-01 08:00 -> Wed 2024-05-01 08:20",
                    "Capture Cadence: 10m (inferred)",
                    "Temporal Gaps: 0",
                    "Output Resolution: 1280x720, mismatched frames: 0",
                    "Exposure Normalization: enabled, reference EV: 9.4, missing tags: 1, "
                    "clamped frames: 2, fixed aperture assumed: yes",
                    "Total Video Frames: 3",
                    "Playback Duration: 1s",
                ]
            ),
            id="exposure-enabled-report-reference-ev",
        ),
        pytest.param(
            SequencePlan(
                sorted_records=(
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0001.JPG"),
                        relative_posix_path="IMG_0001.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0002.JPG"),
                        relative_posix_path="IMG_0002.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0003.JPG"),
                        relative_posix_path="IMG_0003.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                ),
                skipped_invalid_count=0,
                cadence_analysis=CadenceAnalysis(
                    capture_cadence=datetime.timedelta(minutes=10),
                    cadence_is_configured=False,
                    temporal_gaps=(),
                ),
                dimension_plan=DimensionPlan(
                    output_dimensions=FrameDimensions(width=1280, height=720),
                    dominant_aspect_ratio=1.5,
                    target_aspect_ratio=1.5,
                    mismatched_indices=frozenset(),
                ),
                exposure_plan=ExposurePlan(
                    enabled=True,
                    reference_exposure_ev=None,
                    frame_ev_shifts=(0.0, 0.0, 0.0),
                    frame_gains=(1.0, 1.0, 1.0),
                    missing_exposure_count=3,
                    clamped_frame_count=0,
                    assumed_fixed_aperture=False,
                ),
                slate_frames_per_gap=20,
                total_video_frames=3,
                playback_duration_seconds=0.3,
            ),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("/photos")),
                exposure=ExposureConfig(normalize_exposure=True, max_ev_shift=4.0),
            ),
            "\n".join(
                [
                    "Image Sequence: 3 Source Images, 0 skipped",
                    "Span: Wed 2024-05-01 08:00 -> Wed 2024-05-01 08:20",
                    "Capture Cadence: 10m (inferred)",
                    "Temporal Gaps: 0",
                    "Output Resolution: 1280x720, mismatched frames: 0",
                    "Exposure Normalization: enabled, reference EV: n/a, missing tags: 3, "
                    "clamped frames: 0, fixed aperture assumed: no",
                    "Total Video Frames: 3",
                    "Playback Duration: 1s",
                ]
            ),
            id="exposure-enabled-without-usable-tags-reports-na",
        ),
        pytest.param(
            SequencePlan(
                sorted_records=(
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0001.JPG"),
                        relative_posix_path="IMG_0001.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0002.JPG"),
                        relative_posix_path="IMG_0002.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0003.JPG"),
                        relative_posix_path="IMG_0003.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0004.JPG"),
                        relative_posix_path="IMG_0004.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 30),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0005.JPG"),
                        relative_posix_path="IMG_0005.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 40),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                ),
                skipped_invalid_count=2,
                cadence_analysis=CadenceAnalysis(
                    capture_cadence=datetime.timedelta(minutes=10),
                    cadence_is_configured=True,
                    temporal_gaps=(),
                ),
                dimension_plan=DimensionPlan(
                    output_dimensions=FrameDimensions(width=1280, height=720),
                    dominant_aspect_ratio=1.5,
                    target_aspect_ratio=1.5,
                    mismatched_indices=frozenset(),
                ),
                exposure_plan=ExposurePlan(
                    enabled=False,
                    reference_exposure_ev=None,
                    frame_ev_shifts=(0.0, 0.0, 0.0, 0.0, 0.0),
                    frame_gains=(1.0, 1.0, 1.0, 1.0, 1.0),
                    missing_exposure_count=0,
                    clamped_frame_count=0,
                    assumed_fixed_aperture=False,
                ),
                slate_frames_per_gap=20,
                total_video_frames=5,
                playback_duration_seconds=0.5,
            ),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("/photos")),
                gaps=GapConfig(configured_cadence=datetime.timedelta(minutes=10)),
                output=OutputConfig(
                    resolution_spec=ResolutionSpec(preset=ResolutionPreset.P720),
                    aspect_mismatch=AspectMismatchPolicy.PAD,
                    encoding=EncodingConfig(fps=10.0),
                ),
            ),
            "\n".join(
                [
                    "Image Sequence: 5 Source Images, 2 skipped",
                    "Span: Wed 2024-05-01 08:00 -> Wed 2024-05-01 08:40",
                    "Capture Cadence: 10m (configured)",
                    "Temporal Gaps: 0",
                    "Output Resolution: 1280x720, mismatched frames: 0",
                    "Exposure Normalization: disabled",
                    "Total Video Frames: 5",
                    "Playback Duration: 1s",
                ]
            ),
            id="skipped-images-and-configured-cadence",
        ),
        pytest.param(
            SequencePlan(
                sorted_records=(
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0001.JPG"),
                        relative_posix_path="IMG_0001.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0002.JPG"),
                        relative_posix_path="IMG_0002.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0003.JPG"),
                        relative_posix_path="IMG_0003.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0004.JPG"),
                        relative_posix_path="IMG_0004.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 9, 10),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0005.JPG"),
                        relative_posix_path="IMG_0005.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 1, 9, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                    SourceImageRecord(
                        path=pathlib.Path("/photos/IMG_0006.JPG"),
                        relative_posix_path="IMG_0006.JPG",
                        capture_local_time=datetime.datetime(2024, 5, 3, 9, 20),
                        oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    ),
                ),
                skipped_invalid_count=0,
                cadence_analysis=CadenceAnalysis(
                    capture_cadence=datetime.timedelta(minutes=10),
                    cadence_is_configured=False,
                    temporal_gaps=(
                        TemporalGap(
                            before_index=3,
                            previous_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                            next_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                            skipped_duration=datetime.timedelta(minutes=50),
                        ),
                        TemporalGap(
                            before_index=6,
                            previous_local_time=datetime.datetime(2024, 5, 1, 9, 20),
                            next_local_time=datetime.datetime(2024, 5, 3, 9, 20),
                            skipped_duration=datetime.timedelta(days=2),
                        ),
                    ),
                ),
                dimension_plan=DimensionPlan(
                    output_dimensions=FrameDimensions(width=1920, height=1080),
                    dominant_aspect_ratio=1.5,
                    target_aspect_ratio=1.5,
                    mismatched_indices=frozenset({2, 4}),
                ),
                exposure_plan=ExposurePlan(
                    enabled=False,
                    reference_exposure_ev=None,
                    frame_ev_shifts=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    frame_gains=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
                    missing_exposure_count=0,
                    clamped_frame_count=0,
                    assumed_fixed_aperture=False,
                ),
                slate_frames_per_gap=0,
                total_video_frames=6,
                playback_duration_seconds=0.6,
            ),
            RenderConfig(
                scan=ScanConfig(input_dir=pathlib.Path("/photos")),
                gaps=GapConfig(gap_mode=GapMode.NONE),
            ),
            "\n".join(
                [
                    "Image Sequence: 6 Source Images, 0 skipped",
                    "Span: Wed 2024-05-01 08:00 -> Fri 2024-05-03 09:20",
                    "Capture Cadence: 10m (inferred)",
                    "Temporal Gaps: 2",
                    "  before frame 3: Wed 2024-05-01 08:10 -> Wed 2024-05-01 09:00, skipped 50m",
                    "  before frame 6: Wed 2024-05-01 09:20 -> Fri 2024-05-03 09:20, skipped 2d",
                    "Output Resolution: 1920x1080, mismatched frames: 2",
                    "Exposure Normalization: disabled",
                    "Total Video Frames: 6",
                    "Playback Duration: 1s",
                ]
            ),
            id="gap-mode-none-plan-still-lists-gaps",
        ),
    ],
)
def test_format_sequence_summary_renders_exact_report(
    plan: SequencePlan,
    config: RenderConfig,
    expected_summary: str,
) -> None:
    summary = format_sequence_summary(plan, config)

    assert summary == expected_summary
    assert not summary.endswith("\n")
    assert "/photos" not in summary
