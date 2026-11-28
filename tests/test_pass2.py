"""Verify the bounded-memory Pass 2 streaming coordinator."""

import datetime
import logging
import pathlib

import PIL.Image
import pytest

from i2v._errors import CliValidationError, InsufficientSequenceError, InvalidImageError
from i2v._models import (
    AspectMismatchPolicy,
    CadenceAnalysis,
    DimensionPlan,
    ExposureConfig,
    ExposurePlan,
    FrameDimensions,
    GapConfig,
    GapMode,
    Language,
    OutputConfig,
    OverlayConfig,
    OverlayPlacement,
    RenderConfig,
    ScanConfig,
    SequencePlan,
    SourceImageRecord,
    TemporalGap,
)
from i2v._pass2 import run_pass2
from i2v._slates import render_gap_slate_frame

# One tuple per Source Image on disk: file name, capture time, pixel size, and the
# uniform colour it is painted with; `None` writes undecodable bytes instead.
type ImageFileSpec = tuple[
    str,
    datetime.datetime,
    tuple[int, int],
    tuple[int, int, int] | None,
]

# 32x18 keeps every conformed frame, slate render, and overlay cheap to compare while
# still exercising the resolution-scaled typography of both synthetic stages.
CANVAS_DIMENSIONS = FrameDimensions(width=32, height=18)
CANVAS_PIXEL_COUNT = 32 * 18
CANVAS_BYTE_COUNT = CANVAS_PIXEL_COUNT * 3
UNDECODABLE_PIXEL_PAYLOAD = b"undecodable source image payload"


class CapturingFrameSink:
    """Capture every written rgb24 payload so emission order and content can be asserted."""

    def __init__(self) -> None:
        self.payloads: list[bytes] = []

    def write_rgb24_frame(self, frame_bytes: bytes) -> None:
        self.payloads.append(frame_bytes)

    @property
    def payload_lengths(self) -> list[int]:
        """Return the byte length of every written payload."""
        return [len(payload) for payload in self.payloads]

    @property
    def first_pixels(self) -> list[tuple[int, int, int]]:
        """Return the top-left pixel of every written payload."""
        return [(payload[0], payload[1], payload[2]) for payload in self.payloads]


@pytest.mark.parametrize(
    ("image_files", "expected_first_pixels", "expected_payloads"),
    [
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    (60, 110, 160),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            [(50, 100, 150), (60, 110, 160), (70, 120, 170)],
            [
                bytes((50, 100, 150)) * CANVAS_PIXEL_COUNT,
                bytes((60, 110, 160)) * CANVAS_PIXEL_COUNT,
                bytes((70, 120, 170)) * CANVAS_PIXEL_COUNT,
            ],
            id="three-distinct-uniform-frames",
        ),
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
            ),
            [(50, 100, 150), (50, 100, 150)],
            [
                bytes((50, 100, 150)) * CANVAS_PIXEL_COUNT,
                bytes((50, 100, 150)) * CANVAS_PIXEL_COUNT,
            ],
            id="two-identical-frames-are-written-as-separate-payloads",
        ),
    ],
)
def test_emit_one_frame_per_source_image_in_record_order(
    tmp_path: pathlib.Path,
    image_files: tuple[ImageFileSpec, ...],
    expected_first_pixels: list[tuple[int, int, int]],
    expected_payloads: list[bytes],
) -> None:
    for file_name, _, image_size, colour in image_files:
        assert colour is not None
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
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
        slate_frames_per_gap=3,
        total_video_frames=3,
        playback_duration_seconds=0.3,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos")),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    assert frame_sink.first_pixels == expected_first_pixels
    assert frame_sink.payloads == expected_payloads
    assert frame_sink.payload_lengths == [CANVAS_BYTE_COUNT] * len(image_files)
    assert result.emitted_source_frames == len(image_files)
    assert result.emitted_gap_slate_frames == 0
    assert result.total_emitted_frames == len(image_files)
    assert result.skipped_decode_count == 0
    assert result.output_path == pathlib.Path("/videos/time-lapse.mp4")


@pytest.mark.parametrize(
    (
        "gap_mode",
        "slate_frames_per_gap",
        "planned_temporal_gaps",
        "third_capture_time",
        "expected_slate_gap",
        "expected_slate_frame_count",
        "expected_first_pixels",
    ),
    [
        pytest.param(
            GapMode.SLATE,
            3,
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2026, 11, 28, 6, 1, 0),
                    next_local_time=datetime.datetime(2026, 11, 28, 6, 10, 0),
                    skipped_duration=datetime.timedelta(minutes=9),
                ),
            ),
            datetime.datetime(2026, 11, 28, 6, 10, 0),
            TemporalGap(
                before_index=3,
                previous_local_time=datetime.datetime(2026, 11, 28, 6, 1, 0),
                next_local_time=datetime.datetime(2026, 11, 28, 6, 10, 0),
                skipped_duration=datetime.timedelta(minutes=9),
            ),
            3,
            [
                (50, 100, 150),
                (60, 110, 160),
                (20, 20, 20),
                (20, 20, 20),
                (20, 20, 20),
                (70, 120, 170),
            ],
            id="slate-inserted-immediately-before-the-post-gap-frame",
        ),
        pytest.param(
            GapMode.NONE,
            0,
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2026, 11, 28, 6, 1, 0),
                    next_local_time=datetime.datetime(2026, 11, 28, 6, 10, 0),
                    skipped_duration=datetime.timedelta(minutes=9),
                ),
            ),
            datetime.datetime(2026, 11, 28, 6, 10, 0),
            None,
            0,
            [(50, 100, 150), (60, 110, 160), (70, 120, 170)],
            id="none-mode-stitches-directly-across-the-gap",
        ),
        pytest.param(
            GapMode.SLATE,
            3,
            (),
            datetime.datetime(2026, 11, 28, 6, 2, 30),
            None,
            0,
            [(50, 100, 150), (60, 110, 160), (70, 120, 170)],
            id="elapsed-exactly-at-the-threshold-is-not-a-gap",
        ),
    ],
)
def test_insert_gap_slate_frames_at_the_emitted_gap_boundary(
    tmp_path: pathlib.Path,
    gap_mode: GapMode,
    slate_frames_per_gap: int,
    planned_temporal_gaps: tuple[TemporalGap, ...],
    third_capture_time: datetime.datetime,
    expected_slate_gap: TemporalGap | None,
    expected_slate_frame_count: int,
    expected_first_pixels: list[tuple[int, int, int]],
) -> None:
    image_files: tuple[ImageFileSpec, ...] = (
        (
            "frame-0.png",
            datetime.datetime(2026, 11, 28, 6, 0, 0),
            (32, 18),
            (50, 100, 150),
        ),
        (
            "frame-1.png",
            datetime.datetime(2026, 11, 28, 6, 1, 0),
            (32, 18),
            (60, 110, 160),
        ),
        (
            "frame-2.png",
            third_capture_time,
            (32, 18),
            (70, 120, 170),
        ),
    )
    for file_name, _, image_size, colour in image_files:
        assert colour is not None
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=planned_temporal_gaps,
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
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
        slate_frames_per_gap=slate_frames_per_gap,
        total_video_frames=3 + expected_slate_frame_count,
        playback_duration_seconds=0.3,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos")),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        gaps=GapConfig(gap_mode=gap_mode),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    assert frame_sink.first_pixels == expected_first_pixels
    assert [len(payload) for payload in frame_sink.payloads] == [CANVAS_BYTE_COUNT] * (
        3 + expected_slate_frame_count
    )
    if expected_slate_gap is not None:
        expected_slate_payload = render_gap_slate_frame(
            expected_slate_gap, CANVAS_DIMENSIONS, Language.EN
        )
        slate_payloads = frame_sink.payloads[2 : 2 + slate_frames_per_gap]
        assert slate_payloads == [expected_slate_payload] * slate_frames_per_gap
    assert frame_sink.payloads[0] == bytes((50, 100, 150)) * CANVAS_PIXEL_COUNT
    assert frame_sink.payloads[-1] == bytes((70, 120, 170)) * CANVAS_PIXEL_COUNT
    assert result.emitted_source_frames == 3
    assert result.emitted_gap_slate_frames == expected_slate_frame_count
    assert result.total_emitted_frames == 3 + expected_slate_frame_count
    assert result.skipped_decode_count == 0


@pytest.mark.parametrize(
    ("image_files", "expected_first_pixels"),
    [
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    None,
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    (60, 110, 160),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            [(60, 110, 160), (70, 120, 170)],
            id="corrupt-first-record",
        ),
    ],
)
def test_skip_invalid_does_not_emit_a_leading_gap_slate(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    image_files: tuple[ImageFileSpec, ...],
    expected_first_pixels: list[tuple[int, int, int]],
) -> None:
    for file_name, _, image_size, colour in image_files:
        if colour is None:
            (tmp_path / file_name).write_bytes(UNDECODABLE_PIXEL_PAYLOAD)
            continue
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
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
        slate_frames_per_gap=3,
        total_video_frames=3,
        playback_duration_seconds=0.3,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos"), skip_invalid=True),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    with caplog.at_level(logging.WARNING):
        result = run_pass2(plan, config, frame_sink)

    assert frame_sink.first_pixels == expected_first_pixels
    assert frame_sink.payload_lengths == [CANVAS_BYTE_COUNT] * 2
    assert result.emitted_source_frames == 2
    assert result.emitted_gap_slate_frames == 0
    assert result.total_emitted_frames == 2
    assert result.skipped_decode_count == 1
    assert len(caplog.messages) == 1
    assert "frame-0.png" in caplog.messages[0]
    assert str(tmp_path) not in caplog.messages[0]


@pytest.mark.parametrize(
    ("image_files", "expected_first_pixels"),
    [
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    None,
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 10, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            [(50, 100, 150), (20, 20, 20), (20, 20, 20), (20, 20, 20), (70, 120, 170)],
            id="skipped-middle-record-widens-the-emitted-gap",
        ),
    ],
)
def test_skip_invalid_recomputes_the_gap_across_the_surviving_neighbours(
    tmp_path: pathlib.Path,
    image_files: tuple[ImageFileSpec, ...],
    expected_first_pixels: list[tuple[int, int, int]],
) -> None:
    for file_name, _, image_size, colour in image_files:
        if colour is None:
            (tmp_path / file_name).write_bytes(UNDECODABLE_PIXEL_PAYLOAD)
            continue
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=(
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2026, 11, 28, 6, 1, 0),
                    next_local_time=datetime.datetime(2026, 11, 28, 6, 10, 0),
                    skipped_duration=datetime.timedelta(minutes=9),
                ),
            ),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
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
        slate_frames_per_gap=3,
        total_video_frames=6,
        playback_duration_seconds=0.6,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos"), skip_invalid=True),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    # The surviving neighbours are 10 minutes apart, so the slate spans the full
    # emitted boundary instead of the plan's original 9-minute pair; the gap names
    # the skipped record's 1-based sorted position (C-7).
    emitted_boundary_gap = TemporalGap(
        before_index=3,
        previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
        next_local_time=datetime.datetime(2026, 11, 28, 6, 10, 0),
        skipped_duration=datetime.timedelta(minutes=10),
    )
    expected_slate_payload = render_gap_slate_frame(
        emitted_boundary_gap, CANVAS_DIMENSIONS, Language.EN
    )

    assert frame_sink.first_pixels == expected_first_pixels
    assert frame_sink.payloads[1:4] == [expected_slate_payload] * 3
    assert result.emitted_source_frames == 2
    assert result.emitted_gap_slate_frames == 3
    assert result.total_emitted_frames == 5
    assert result.skipped_decode_count == 1


@pytest.mark.parametrize(
    (
        "image_files",
        "skip_invalid",
        "capture_cadence",
        "expected_captured_gaps",
        "expected_first_pixels",
        "expected_source_frames",
        "expected_slate_frames",
    ),
    [
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    None,
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 10, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            True,
            datetime.timedelta(minutes=1),
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2026, 11, 28, 6, 0, 0),
                    next_local_time=datetime.datetime(2026, 11, 28, 6, 10, 0),
                    skipped_duration=datetime.timedelta(minutes=10),
                ),
            ),
            [(50, 100, 150), (32, 32, 32), (32, 32, 32), (32, 32, 32), (70, 120, 170)],
            2,
            3,
            id="skipped-middle-record-names-the-skipped-sorted-position",
        ),
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    (60, 110, 160),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 10, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
                (
                    "frame-3.png",
                    datetime.datetime(2026, 11, 28, 6, 11, 0),
                    (32, 18),
                    (80, 130, 180),
                ),
                (
                    "frame-4.png",
                    datetime.datetime(2026, 11, 28, 6, 20, 0),
                    (32, 18),
                    (90, 140, 190),
                ),
            ),
            False,
            datetime.timedelta(minutes=1),
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2026, 11, 28, 6, 1, 0),
                    next_local_time=datetime.datetime(2026, 11, 28, 6, 10, 0),
                    skipped_duration=datetime.timedelta(minutes=9),
                ),
                TemporalGap(
                    before_index=5,
                    previous_local_time=datetime.datetime(2026, 11, 28, 6, 11, 0),
                    next_local_time=datetime.datetime(2026, 11, 28, 6, 20, 0),
                    skipped_duration=datetime.timedelta(minutes=9),
                ),
            ),
            [
                (50, 100, 150),
                (60, 110, 160),
                (32, 32, 32),
                (32, 32, 32),
                (32, 32, 32),
                (70, 120, 170),
                (80, 130, 180),
                (32, 32, 32),
                (32, 32, 32),
                (32, 32, 32),
                (90, 140, 190),
            ],
            5,
            6,
            id="two-gaps-render-two-slate-payloads",
        ),
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0, 2),
                    (32, 18),
                    (60, 110, 160),
                ),
            ),
            False,
            datetime.timedelta(microseconds=1),
            (),
            [(50, 100, 150), (60, 110, 160)],
            2,
            0,
            id="sub-microsecond-elapsed-stays-inside-the-timedelta-threshold",
        ),
    ],
)
def test_render_the_actual_temporal_gap_once_per_emitted_gap(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    image_files: tuple[ImageFileSpec, ...],
    skip_invalid: bool,
    capture_cadence: datetime.timedelta,
    expected_captured_gaps: tuple[TemporalGap, ...],
    expected_first_pixels: list[tuple[int, int, int]],
    expected_source_frames: int,
    expected_slate_frames: int,
) -> None:
    for file_name, _, image_size, colour in image_files:
        if colour is None:
            (tmp_path / file_name).write_bytes(UNDECODABLE_PIXEL_PAYLOAD)
            continue
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=capture_cadence,
            cadence_is_configured=True,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
            mismatched_indices=frozenset(),
        ),
        exposure_plan=ExposurePlan(
            enabled=False,
            reference_exposure_ev=None,
            frame_ev_shifts=(0.0,) * len(image_files),
            frame_gains=(1.0,) * len(image_files),
            missing_exposure_count=0,
            clamped_frame_count=0,
            assumed_fixed_aperture=False,
        ),
        slate_frames_per_gap=3,
        total_video_frames=len(image_files) + expected_slate_frames,
        playback_duration_seconds=0.3,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos"), skip_invalid=skip_invalid),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    slate_sentinel_payload = bytes((32, 32, 32)) * CANVAS_PIXEL_COUNT
    captured_gaps: list[TemporalGap] = []

    def spy_render_gap_slate_frame(
        gap: TemporalGap,
        target_dimensions: FrameDimensions,
        language: Language,
    ) -> bytes:
        captured_gaps.append(gap)
        return slate_sentinel_payload

    monkeypatch.setattr("i2v._pass2.render_gap_slate_frame", spy_render_gap_slate_frame)
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    assert tuple(captured_gaps) == expected_captured_gaps
    # Each Temporal Gap renders its slate payload exactly once; only the write is
    # repeated, so render cost and memory do not scale with the slate duration.
    assert len(captured_gaps) == len(expected_captured_gaps)
    assert frame_sink.first_pixels == expected_first_pixels
    assert frame_sink.payloads.count(slate_sentinel_payload) == expected_slate_frames
    assert result.emitted_source_frames == expected_source_frames
    assert result.emitted_gap_slate_frames == expected_slate_frames
    assert result.total_emitted_frames == expected_source_frames + expected_slate_frames


@pytest.mark.parametrize(
    ("image_files", "offending_file_name"),
    [
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    None,
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            "frame-1.png",
            id="corrupt-interior-record",
        ),
    ],
)
def test_propagate_invalid_image_error_when_skip_invalid_is_disabled(
    tmp_path: pathlib.Path,
    image_files: tuple[ImageFileSpec, ...],
    offending_file_name: str,
) -> None:
    for file_name, _, image_size, colour in image_files:
        if colour is None:
            (tmp_path / file_name).write_bytes(UNDECODABLE_PIXEL_PAYLOAD)
            continue
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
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
        slate_frames_per_gap=3,
        total_video_frames=3,
        playback_duration_seconds=0.3,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos"), skip_invalid=False),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    with pytest.raises(InvalidImageError) as error_info:
        run_pass2(plan, config, frame_sink)

    assert error_info.value.offending_path == tmp_path / offending_file_name
    assert frame_sink.first_pixels == [(50, 100, 150)]


@pytest.mark.parametrize(
    ("image_files", "expected_first_pixels"),
    [
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    None,
                ),
            ),
            [(50, 100, 150)],
            id="single-surviving-source-image",
        ),
    ],
)
def test_raise_insufficient_sequence_error_when_fewer_than_two_frames_emit(
    tmp_path: pathlib.Path,
    image_files: tuple[ImageFileSpec, ...],
    expected_first_pixels: list[tuple[int, int, int]],
) -> None:
    for file_name, _, image_size, colour in image_files:
        if colour is None:
            (tmp_path / file_name).write_bytes(UNDECODABLE_PIXEL_PAYLOAD)
            continue
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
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
        slate_frames_per_gap=3,
        total_video_frames=2,
        playback_duration_seconds=0.2,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos"), skip_invalid=True),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    with pytest.raises(InsufficientSequenceError):
        run_pass2(plan, config, frame_sink)

    assert frame_sink.first_pixels == expected_first_pixels


@pytest.mark.parametrize(
    ("image_files", "aspect_mismatch", "mismatched_indices", "expected_warning_count"),
    [
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 32),
                    (60, 110, 160),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            AspectMismatchPolicy.PAD,
            frozenset({1}),
            1,
            id="pad-warns-once-for-the-planned-mismatched-index",
        ),
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 32),
                    (60, 110, 160),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            AspectMismatchPolicy.PAD,
            frozenset(),
            0,
            id="pad-stays-silent-without-a-planned-mismatch",
        ),
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 32),
                    (60, 110, 160),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            AspectMismatchPolicy.CROP,
            frozenset({1}),
            0,
            id="crop-never-warns-even-for-a-planned-mismatch",
        ),
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (57, 32),
                    (60, 110, 160),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            AspectMismatchPolicy.FAIL,
            frozenset({1}),
            0,
            id="fail-never-warns-even-for-a-planned-mismatch",
        ),
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (57, 32),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (57, 32),
                    (60, 110, 160),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (57, 32),
                    (70, 120, 170),
                ),
            ),
            AspectMismatchPolicy.FAIL,
            frozenset(),
            0,
            id="fail-0.2-percent-off-ratio-stays-inside-the-tolerance",
        ),
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (16, 9),
                    (50, 100, 150),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (16, 9),
                    (60, 110, 160),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (16, 9),
                    (70, 120, 170),
                ),
            ),
            AspectMismatchPolicy.FAIL,
            frozenset(),
            0,
            id="fail-exact-ratio-match-neither-warns-nor-raises",
        ),
    ],
)
def test_warn_about_padded_frames_strictly_from_the_planned_mismatch_indices(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    image_files: tuple[ImageFileSpec, ...],
    aspect_mismatch: AspectMismatchPolicy,
    mismatched_indices: frozenset[int],
    expected_warning_count: int,
) -> None:
    for file_name, _, image_size, colour in image_files:
        assert colour is not None
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
            mismatched_indices=mismatched_indices,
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
        slate_frames_per_gap=3,
        total_video_frames=3,
        playback_duration_seconds=0.3,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos")),
        output=OutputConfig(
            output_path=pathlib.Path("/videos/time-lapse.mp4"),
            aspect_mismatch=aspect_mismatch,
        ),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    with caplog.at_level(logging.WARNING):
        result = run_pass2(plan, config, frame_sink)

    assert len(caplog.messages) == expected_warning_count
    if expected_warning_count > 0:
        assert "frame-1.png" in caplog.messages[0]
        assert str(tmp_path) not in caplog.messages[0]
    assert frame_sink.payload_lengths == [CANVAS_BYTE_COUNT] * 3
    assert result.emitted_source_frames == 3


@pytest.mark.parametrize(
    (
        "image_files",
        "skip_invalid",
        "frame_gains",
        "expected_first_pixels",
        "expected_source_frames",
        "expected_skipped_decode_count",
    ),
    [
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (128, 128, 128),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    (128, 128, 128),
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (32, 18),
                    (128, 128, 128),
                ),
            ),
            False,
            (1.0, 0.0625, 2.0),
            [(128, 128, 128), (31, 31, 31), (176, 176, 176)],
            3,
            0,
            id="identity-darken-and-brighten-in-record-order",
        ),
        pytest.param(
            (
                (
                    "frame-0.png",
                    datetime.datetime(2026, 11, 28, 6, 0, 0),
                    (32, 18),
                    (128, 128, 128),
                ),
                (
                    "frame-1.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    None,
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 1, 0),
                    (32, 18),
                    (128, 128, 128),
                ),
            ),
            True,
            (1.0, 0.0625, 2.0),
            [(128, 128, 128), (176, 176, 176)],
            2,
            1,
            id="skipped-record-keeps-the-remaining-gains-index-aligned",
        ),
    ],
)
def test_apply_frame_gains_from_the_exposure_plan_in_record_order(
    tmp_path: pathlib.Path,
    image_files: tuple[ImageFileSpec, ...],
    skip_invalid: bool,
    frame_gains: tuple[float, ...],
    expected_first_pixels: list[tuple[int, int, int]],
    expected_source_frames: int,
    expected_skipped_decode_count: int,
) -> None:
    for file_name, _, image_size, colour in image_files:
        if colour is None:
            (tmp_path / file_name).write_bytes(UNDECODABLE_PIXEL_PAYLOAD)
            continue
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
            mismatched_indices=frozenset(),
        ),
        exposure_plan=ExposurePlan(
            enabled=True,
            reference_exposure_ev=7.5,
            frame_ev_shifts=(0.0, -4.0, 1.0),
            frame_gains=frame_gains,
            missing_exposure_count=0,
            clamped_frame_count=0,
            assumed_fixed_aperture=False,
        ),
        slate_frames_per_gap=3,
        total_video_frames=len(image_files),
        playback_duration_seconds=0.3,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos"), skip_invalid=skip_invalid),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        exposure=ExposureConfig(normalize_exposure=True),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    # 128 mid-grey stays at 128 under gain 1.0, darkens at 0.0625, and brightens at
    # 2.0; the second case proves the skipped record's gain is not applied to its
    # successor.
    assert frame_sink.first_pixels == expected_first_pixels
    for payload, first_pixel in zip(frame_sink.payloads, expected_first_pixels, strict=True):
        assert payload == bytes(first_pixel) * CANVAS_PIXEL_COUNT
    assert result.emitted_source_frames == expected_source_frames
    assert result.skipped_decode_count == expected_skipped_decode_count


@pytest.mark.parametrize(
    ("timestamp_enabled", "day_dial_enabled", "expected_payload_differs"),
    [
        pytest.param(False, False, False, id="both-overlays-disabled-keep-the-conformed-bytes"),
        pytest.param(True, True, True, id="both-overlays-enabled-change-the-bytes"),
    ],
)
def test_annotate_frames_only_when_an_overlay_is_enabled(
    tmp_path: pathlib.Path,
    timestamp_enabled: bool,
    day_dial_enabled: bool,
    expected_payload_differs: bool,
) -> None:
    image_files: tuple[ImageFileSpec, ...] = (
        (
            "frame-0.png",
            datetime.datetime(2026, 11, 28, 6, 0, 0),
            (32, 18),
            (50, 100, 150),
        ),
        (
            "frame-1.png",
            datetime.datetime(2026, 11, 28, 6, 1, 0),
            (32, 18),
            (60, 110, 160),
        ),
    )
    for file_name, _, image_size, colour in image_files:
        assert colour is not None
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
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
        slate_frames_per_gap=3,
        total_video_frames=2,
        playback_duration_seconds=0.2,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos")),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=timestamp_enabled),
            day_dial=OverlayPlacement(enabled=day_dial_enabled),
        ),
    )
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    conformed_payload = bytes((50, 100, 150)) * CANVAS_PIXEL_COUNT
    assert (frame_sink.payloads[0] != conformed_payload) is expected_payload_differs
    assert frame_sink.payload_lengths == [CANVAS_BYTE_COUNT] * 2
    assert result.emitted_source_frames == 2


@pytest.mark.parametrize(
    ("output_path",),
    [
        pytest.param(None, id="encode-configuration-without-a-destination"),
    ],
)
def test_raise_cli_validation_error_when_the_output_path_is_missing(
    tmp_path: pathlib.Path,
    output_path: pathlib.Path | None,
) -> None:
    image_files: tuple[ImageFileSpec, ...] = (
        (
            "frame-0.png",
            datetime.datetime(2026, 11, 28, 6, 0, 0),
            (32, 18),
            (50, 100, 150),
        ),
        (
            "frame-1.png",
            datetime.datetime(2026, 11, 28, 6, 1, 0),
            (32, 18),
            (60, 110, 160),
        ),
    )
    for file_name, _, image_size, colour in image_files:
        assert colour is not None
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    records = tuple(
        SourceImageRecord(
            path=tmp_path / file_name,
            relative_posix_path=file_name,
            capture_local_time=capture_time,
            oriented_dimensions=FrameDimensions(width=image_size[0], height=image_size[1]),
        )
        for file_name, capture_time, image_size, _ in image_files
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=1),
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=CANVAS_DIMENSIONS,
            dominant_aspect_ratio=32 / 18,
            target_aspect_ratio=32 / 18,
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
        slate_frames_per_gap=3,
        total_video_frames=2,
        playback_duration_seconds=0.2,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos")),
        output=OutputConfig(output_path=output_path),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    with pytest.raises(CliValidationError):
        run_pass2(plan, config, frame_sink)

    # The destination is only needed to report the result, so the frames of the
    # sequence are streamed before the missing path is rejected.
    assert frame_sink.payload_lengths == [CANVAS_BYTE_COUNT] * 2
