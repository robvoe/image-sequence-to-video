"""Verify the bounded-memory Pass 2 streaming coordinator."""

import collections.abc
import concurrent.futures
import datetime
import logging
import pathlib
import struct
import threading
import time
import zlib

import PIL.Image
import pytest

import i2v._pass2 as pass2_module
from i2v._errors import CliValidationError, InsufficientSequenceError, InvalidImageError
from i2v._models import (
    AspectMismatchPolicy,
    CadenceAnalysis,
    DimensionPlan,
    ExecutionConfig,
    ExposureConfig,
    ExposurePlan,
    FrameDimensions,
    GapConfig,
    GapMode,
    Language,
    OutputConfig,
    OverlayConfig,
    OverlayPlacement,
    PadConfig,
    PadMode,
    RenderConfig,
    ScanConfig,
    SequencePlan,
    SourceImageRecord,
    TemporalGap,
    WindowConfig,
)
from i2v._pass2 import run_pass2
from i2v._progress import ProgressController
from i2v._slates import render_gap_slate_frame
from i2v._windows import parse_capture_window_rule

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
# A worker handshake must never hang the suite: the timeout is long past the microseconds
# a frame needs, so it only fires when the concurrency it coordinates is missing.
ORDERING_EVENT_TIMEOUT_SECONDS = 5.0
# Parked frames only have to outlast the coordinator's microsecond-scale failure path
# before the pool joins them, so a fraction of a second is a wide margin.
CLEANUP_BLOCK_TIMEOUT_SECONDS = 0.5
# Cleanup-test pools carry a unique thread-name prefix, so one surviving worker is
# distinguishable from every other thread in the process.
CLEANUP_POOL_THREAD_NAME_PREFIX = "i2v-pass2-cleanup"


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


class FailingEncoderPipeSink:
    """Reject every write, as an encoder that closed its stdin pipe does."""

    def __init__(self) -> None:
        self.payloads: list[bytes] = []

    def write_rgb24_frame(self, frame_bytes: bytes) -> None:
        self.payloads.append(frame_bytes)
        raise BrokenPipeError("the encoder closed its stdin pipe")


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

    with caplog.at_level(logging.DEBUG, logger="i2v"):
        result = run_pass2(plan, config, frame_sink)

    debug_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.DEBUG and record.name.startswith("i2v")
    ]
    warning_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.WARNING and record.name.startswith("i2v")
    ]
    assert frame_sink.first_pixels == expected_first_pixels
    assert frame_sink.payload_lengths == [CANVAS_BYTE_COUNT] * 2
    assert result.emitted_source_frames == 2
    assert result.emitted_gap_slate_frames == 0
    assert result.total_emitted_frames == 2
    assert result.skipped_decode_count == 1
    assert len(debug_messages) == 1
    assert "frame-0.png" in debug_messages[0]
    assert "undecodable image data" in debug_messages[0]
    assert str(tmp_path) not in debug_messages[0]
    assert len(warning_messages) == 1
    assert warning_messages[0].endswith(": 1")
    assert str(tmp_path) not in warning_messages[0]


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
    # the 1-based sorted position of the Source Image that follows it.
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
    ("image_files", "aspect_mismatch", "mismatched_indices"),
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
            id="pad-conforms-the-planned-mismatch-without-a-warning",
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
            id="pad-matches-the-canvas-without-a-warning",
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
            id="fail-exact-ratio-match-neither-warns-nor-raises",
        ),
    ],
)
def test_conform_mismatched_frames_without_any_per_frame_warning(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    image_files: tuple[ImageFileSpec, ...],
    aspect_mismatch: AspectMismatchPolicy,
    mismatched_indices: frozenset[int],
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

    # Aspect-Ratio Conforming runs on the worker threads, so a padded frame is never a
    # per-frame warning: Pass 1 already reported the mismatched aspect-ratio groups.
    assert caplog.messages == []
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


def test_workers_one_renders_serially_without_a_thread_pool(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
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
            datetime.datetime(2026, 11, 28, 6, 2, 0),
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
        execution=ExecutionConfig(workers=1),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    real_render_source_frame = pass2_module._render_source_frame
    in_flight_count = 0
    peak_in_flight = 0
    in_flight_lock = threading.Lock()

    def instrumented_render_source_frame(
        record: SourceImageRecord,
        record_index: int,
        frame_plan: SequencePlan,
        frame_config: RenderConfig,
    ) -> bytes:
        nonlocal in_flight_count, peak_in_flight
        with in_flight_lock:
            in_flight_count += 1
            peak_in_flight = max(peak_in_flight, in_flight_count)
        try:
            return real_render_source_frame(record, record_index, frame_plan, frame_config)
        finally:
            with in_flight_lock:
                in_flight_count -= 1

    def reject_thread_pool(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"a strictly serial run built a thread pool: {args} {kwargs}")

    monkeypatch.setattr(
        pass2_module,
        "_render_source_frame",
        instrumented_render_source_frame,
    )
    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", reject_thread_pool)
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    assert peak_in_flight == 1
    assert frame_sink.first_pixels == [(50, 100, 150), (60, 110, 160), (70, 120, 170)]
    assert result.emitted_source_frames == 3


def test_parallel_workers_render_out_of_order_with_strict_sink_ordering(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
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
            datetime.datetime(2026, 11, 28, 6, 2, 0),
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
        execution=ExecutionConfig(workers=4),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    real_render_source_frame = pass2_module._render_source_frame
    # Frame 1 publishes its own completion, and frame 0 records its completion only after
    # waiting for that signal, so the out-of-order finish is enforced, never slept for.
    second_frame_completed = threading.Event()
    completion_lock = threading.Lock()
    completed_indices: list[int] = []
    render_threads: dict[int, threading.Thread] = {}

    def instrumented_render_source_frame(
        record: SourceImageRecord,
        record_index: int,
        frame_plan: SequencePlan,
        frame_config: RenderConfig,
    ) -> bytes:
        with completion_lock:
            render_threads[record_index] = threading.current_thread()
        frame_bytes = real_render_source_frame(record, record_index, frame_plan, frame_config)
        if record_index == 0 and not second_frame_completed.wait(ORDERING_EVENT_TIMEOUT_SECONDS):
            # A serial coordinator reaches this timeout, turning the missing concurrency
            # into an explicit failure instead of a lucky frame order.
            raise AssertionError("frame 1 never completed while frame 0 was rendering")
        with completion_lock:
            completed_indices.append(record_index)
        if record_index == 1:
            second_frame_completed.set()
        return frame_bytes

    monkeypatch.setattr(
        pass2_module,
        "_render_source_frame",
        instrumented_render_source_frame,
    )
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    assert completed_indices.index(1) < completed_indices.index(0)
    # Both frames were rendering at the same moment, so they cannot share one thread.
    assert render_threads[0] is not render_threads[1]
    assert render_threads[0] is not threading.main_thread()
    assert frame_sink.first_pixels == [(50, 100, 150), (60, 110, 160), (70, 120, 170)]
    assert result.emitted_source_frames == 3


@pytest.mark.parametrize(
    ("workers", "image_file_count"),
    [
        pytest.param(2, 9, id="two-workers-nine-frames"),
        pytest.param(3, 9, id="three-workers-nine-frames"),
    ],
)
def test_lookahead_never_exceeds_two_frames_per_worker(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    workers: int,
    image_file_count: int,
) -> None:
    image_files: tuple[ImageFileSpec, ...] = tuple(
        (
            f"frame-{file_index}.png",
            datetime.datetime(2026, 11, 28, 6, file_index, 0),
            (32, 18),
            (50, 100, 150),
        )
        for file_index in range(image_file_count)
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
            frame_ev_shifts=(0.0,) * image_file_count,
            frame_gains=(1.0,) * image_file_count,
            missing_exposure_count=0,
            clamped_frame_count=0,
            assumed_fixed_aperture=False,
        ),
        slate_frames_per_gap=3,
        total_video_frames=image_file_count,
        playback_duration_seconds=0.9,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos")),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        execution=ExecutionConfig(workers=workers),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()
    original_submit = concurrent.futures.ThreadPoolExecutor.submit
    submitted_count = 0
    peak_in_flight = 0
    post_fill_submit_windows: list[int] = []

    def counting_submit(
        executor: concurrent.futures.ThreadPoolExecutor,
        function: collections.abc.Callable[..., object],
        *args: object,
        **kwargs: object,
    ) -> concurrent.futures.Future[object]:
        nonlocal submitted_count, peak_in_flight
        if submitted_count >= 2 * workers:
            # Every submit after the initial fill may only happen once the retired head
            # was really written, so exactly one slot of the window must be free.
            post_fill_submit_windows.append(submitted_count - len(frame_sink.payloads))
        future = original_submit(executor, function, *args, **kwargs)
        submitted_count += 1
        # Every written frame retires exactly one submitted future here, so the
        # difference is the live lookahead window at the moment of submission.
        peak_in_flight = max(peak_in_flight, submitted_count - len(frame_sink.payloads))
        return future

    monkeypatch.setattr(
        concurrent.futures.ThreadPoolExecutor,
        "submit",
        counting_submit,
    )

    result = run_pass2(plan, config, frame_sink)

    # The documented window is at most two in-flight frames per worker.
    assert peak_in_flight <= 2 * workers
    assert peak_in_flight > workers
    # A refill that merely followed the retire, before the head was written, would show
    # the full window instead of the single free slot.
    assert post_fill_submit_windows != []
    assert set(post_fill_submit_windows) == {2 * workers - 1}
    assert result.emitted_source_frames == image_file_count
    assert len(frame_sink.payloads) == image_file_count


@pytest.mark.parametrize(
    ("corrupt_file_name", "sink_fails", "blocked_from_record_index", "expected_error"),
    [
        pytest.param(
            None,
            True,
            1,
            BrokenPipeError,
            id="encoder-pipe-breaks-on-the-first-frame",
        ),
        pytest.param(
            "frame-1.png",
            False,
            2,
            InvalidImageError,
            id="worker-fails-mid-stream",
        ),
    ],
)
def test_pool_cleanup_cancels_pending_frames_and_shuts_down_when_the_stream_fails(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    corrupt_file_name: str | None,
    sink_fails: bool,
    blocked_from_record_index: int,
    expected_error: type[BaseException],
) -> None:
    image_files: tuple[ImageFileSpec, ...] = tuple(
        (
            f"frame-{file_index}.png",
            datetime.datetime(2026, 11, 28, 6, file_index, 0),
            (32, 18),
            (50, 100, 150),
        )
        for file_index in range(6)
    )
    for file_name, _, image_size, colour in image_files:
        if file_name == corrupt_file_name:
            (tmp_path / file_name).write_bytes(UNDECODABLE_PIXEL_PAYLOAD)
            continue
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
            frame_ev_shifts=(0.0,) * len(image_files),
            frame_gains=(1.0,) * len(image_files),
            missing_exposure_count=0,
            clamped_frame_count=0,
            assumed_fixed_aperture=False,
        ),
        slate_frames_per_gap=3,
        total_video_frames=len(image_files),
        playback_duration_seconds=0.6,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos"), skip_invalid=False),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        execution=ExecutionConfig(workers=2),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    real_render_source_frame = pass2_module._render_source_frame

    def instrumented_render_source_frame(
        record: SourceImageRecord,
        record_index: int,
        frame_plan: SequencePlan,
        frame_config: RenderConfig,
    ) -> bytes:
        if record_index >= blocked_from_record_index:
            # Parking these frames keeps both pool threads busy, so the lookahead behind
            # them is still queued when the coordinator fails; the timeout only releases
            # the pool's own join.
            time.sleep(CLEANUP_BLOCK_TIMEOUT_SECONDS)
        return real_render_source_frame(record, record_index, frame_plan, frame_config)

    pool_executor_class = concurrent.futures.ThreadPoolExecutor
    original_submit = pool_executor_class.submit
    original_shutdown = pool_executor_class.shutdown
    original_cancel = concurrent.futures.Future.cancel
    submitted_futures: list[concurrent.futures.Future[object]] = []
    shutdown_waits: list[bool] = []
    cancel_results: list[bool] = []

    def recording_executor_factory(
        *,
        max_workers: int,
    ) -> concurrent.futures.ThreadPoolExecutor:
        return pool_executor_class(
            max_workers=max_workers,
            thread_name_prefix=CLEANUP_POOL_THREAD_NAME_PREFIX,
        )

    def recording_submit(
        executor: concurrent.futures.ThreadPoolExecutor,
        function: collections.abc.Callable[..., object],
        *args: object,
        **kwargs: object,
    ) -> concurrent.futures.Future[object]:
        future = original_submit(executor, function, *args, **kwargs)
        submitted_futures.append(future)
        return future

    def recording_shutdown(
        executor: concurrent.futures.ThreadPoolExecutor,
        wait: bool = True,
    ) -> None:
        shutdown_waits.append(wait)
        original_shutdown(executor, wait=wait)

    def recording_cancel(future: concurrent.futures.Future[object]) -> bool:
        cancelled = original_cancel(future)
        cancel_results.append(cancelled)
        return cancelled

    monkeypatch.setattr(
        pass2_module,
        "_render_source_frame",
        instrumented_render_source_frame,
    )
    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", recording_executor_factory)
    monkeypatch.setattr(pool_executor_class, "submit", recording_submit)
    monkeypatch.setattr(pool_executor_class, "shutdown", recording_shutdown)
    monkeypatch.setattr(concurrent.futures.Future, "cancel", recording_cancel)
    frame_sink: CapturingFrameSink | FailingEncoderPipeSink = (
        FailingEncoderPipeSink() if sink_fails else CapturingFrameSink()
    )

    with pytest.raises(expected_error):
        run_pass2(plan, config, frame_sink)

    # Only the frame the coordinator had already retired reached the sink.
    assert len(frame_sink.payloads) == 1
    assert len(submitted_futures) >= 4
    assert all(future.done() for future in submitted_futures)
    # Every future still in the lookahead behind the retired head got one cancel attempt.
    # Whether a cancel succeeds depends on whether a worker already picked that future up,
    # so only the attempt count is asserted; the drain itself is pinned by `done()` and the
    # join below.
    assert len(cancel_results) == 3
    assert shutdown_waits == [True]
    surviving_pool_threads = [
        thread.name
        for thread in threading.enumerate()
        if thread.name.startswith(CLEANUP_POOL_THREAD_NAME_PREFIX)
    ]
    assert surviving_pool_threads == []


def test_excluded_capture_window_stitches_the_boundary_without_a_gap_slate(
    tmp_path: pathlib.Path,
) -> None:
    image_files: tuple[ImageFileSpec, ...] = (
        (
            "frame-0.png",
            datetime.datetime(2026, 11, 27, 17, 59, 0),
            (32, 18),
            (50, 100, 150),
        ),
        (
            "frame-1.png",
            datetime.datetime(2026, 11, 30, 8, 1, 0),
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
            capture_cadence=datetime.timedelta(minutes=10),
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
            frame_ev_shifts=(0.0, 0.0),
            frame_gains=(1.0, 1.0),
            missing_exposure_count=0,
            clamped_frame_count=0,
            assumed_fixed_aperture=False,
        ),
        slate_frames_per_gap=3,
        total_video_frames=2,
        playback_duration_seconds=0.2,
        filtered_window_count=4,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos")),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        windows=WindowConfig(
            take_rules=(parse_capture_window_rule("mon-fri 08:00-18:00"),),
        ),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    # Friday evening to Monday morning only touches two active minutes, so the whole
    # weekend sits in an excluded Capture Window and must stitch seamlessly.
    assert frame_sink.first_pixels == [(50, 100, 150), (70, 120, 170)]
    assert result.emitted_gap_slate_frames == 0
    assert result.total_emitted_frames == 2


def test_temporal_gap_inside_an_active_capture_window_reports_the_wall_clock_skip(
    tmp_path: pathlib.Path,
) -> None:
    image_files: tuple[ImageFileSpec, ...] = (
        (
            "frame-0.png",
            datetime.datetime(2026, 11, 27, 17, 30, 0),
            (32, 18),
            (50, 100, 150),
        ),
        (
            "frame-1.png",
            datetime.datetime(2026, 11, 30, 10, 0, 0),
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
    planned_gap = TemporalGap(
        before_index=2,
        previous_local_time=datetime.datetime(2026, 11, 27, 17, 30, 0),
        next_local_time=datetime.datetime(2026, 11, 30, 10, 0, 0),
        skipped_duration=datetime.timedelta(days=2, hours=16, minutes=30),
    )
    plan = SequencePlan(
        sorted_records=records,
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=datetime.timedelta(minutes=10),
            cadence_is_configured=True,
            temporal_gaps=(planned_gap,),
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
        total_video_frames=5,
        playback_duration_seconds=0.5,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos")),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        windows=WindowConfig(
            take_rules=(parse_capture_window_rule("mon-fri 08:00-18:00"),),
        ),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    expected_slate_payload = render_gap_slate_frame(
        planned_gap,
        CANVAS_DIMENSIONS,
        Language.EN,
    )
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    # The active window holds 2h30m of the interval, so the outage is real, and the
    # slate still reports the whole wall-clock skip the camera was away for.
    assert frame_sink.first_pixels == [
        (50, 100, 150),
        (20, 20, 20),
        (20, 20, 20),
        (20, 20, 20),
        (70, 120, 170),
    ]
    assert frame_sink.payloads[1:4] == [expected_slate_payload] * 3
    assert result.emitted_gap_slate_frames == 3
    assert result.total_emitted_frames == 5


def test_excluded_capture_window_stitches_without_a_gap_slate_when_a_neighbour_is_skipped(
    tmp_path: pathlib.Path,
) -> None:
    image_files: tuple[ImageFileSpec, ...] = (
        (
            "frame-0.png",
            datetime.datetime(2026, 11, 27, 17, 59, 0),
            (32, 18),
            (50, 100, 150),
        ),
        (
            "frame-1.png",
            datetime.datetime(2026, 11, 27, 18, 30, 0),
            (32, 18),
            None,
        ),
        (
            "frame-2.png",
            datetime.datetime(2026, 11, 30, 8, 1, 0),
            (32, 18),
            (70, 120, 170),
        ),
    )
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
            capture_cadence=datetime.timedelta(minutes=10),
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
        windows=WindowConfig(
            take_rules=(parse_capture_window_rule("mon-fri 08:00-18:00"),),
        ),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink)

    # Dropping the record captured in the excluded evening must not fabricate a gap
    # across the weekend the Camera was scheduled to skip.
    assert frame_sink.first_pixels == [(50, 100, 150), (70, 120, 170)]
    assert result.emitted_source_frames == 2
    assert result.emitted_gap_slate_frames == 0
    assert result.skipped_decode_count == 1


@pytest.mark.parametrize(
    ("image_files", "planned_temporal_gaps", "expected_total_frames"),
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
                (
                    "frame-3.png",
                    datetime.datetime(2026, 11, 28, 6, 3, 0),
                    (32, 18),
                    (80, 130, 180),
                ),
            ),
            (),
            3,
            id="leading-decode-skip",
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
                    None,
                ),
                (
                    "frame-2.png",
                    datetime.datetime(2026, 11, 28, 6, 10, 0),
                    (32, 18),
                    (70, 120, 170),
                ),
            ),
            (
                TemporalGap(
                    before_index=3,
                    previous_local_time=datetime.datetime(2026, 11, 28, 6, 1, 0),
                    next_local_time=datetime.datetime(2026, 11, 28, 6, 10, 0),
                    skipped_duration=datetime.timedelta(minutes=9),
                ),
            ),
            5,
            id="gap-creating-middle-decode-skip",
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
                    None,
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
            10,
            id="gap-merging-middle-decode-skip",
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
                    datetime.datetime(2026, 11, 28, 6, 2, 0),
                    (32, 18),
                    None,
                ),
            ),
            (),
            2,
            id="trailing-decode-skip",
        ),
    ],
)
def test_pass2_bar_finishes_at_one_hundred_percent_across_decode_skip_topologies(
    tmp_path: pathlib.Path,
    image_files: tuple[ImageFileSpec, ...],
    planned_temporal_gaps: tuple[TemporalGap, ...],
    expected_total_frames: int,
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
            cadence_is_configured=True,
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
            frame_ev_shifts=(0.0,) * len(image_files),
            frame_gains=(1.0,) * len(image_files),
            missing_exposure_count=0,
            clamped_frame_count=0,
            assumed_fixed_aperture=False,
        ),
        slate_frames_per_gap=3,
        total_video_frames=len(image_files) + 3 * len(planned_temporal_gaps),
        playback_duration_seconds=0.5,
    )
    config = RenderConfig(
        scan=ScanConfig(input_dir=pathlib.Path("/photos"), skip_invalid=True),
        output=OutputConfig(output_path=pathlib.Path("/videos/time-lapse.mp4")),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    progress = ProgressController(enabled=False)
    frame_sink = CapturingFrameSink()

    result = run_pass2(plan, config, frame_sink, progress=progress)

    pass2_bar = progress.opened_bars[0]
    assert result.total_emitted_frames == expected_total_frames
    assert len(frame_sink.payloads) == expected_total_frames
    assert pass2_bar.completed == expected_total_frames
    assert pass2_bar.total == expected_total_frames
    assert pass2_bar.leave is True


def test_pass2_logs_every_skip_at_debug_and_emits_one_aggregated_warning(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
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
            None,
        ),
        (
            "frame-2.png",
            datetime.datetime(2026, 11, 28, 6, 2, 0),
            (32, 18),
            (70, 120, 170),
        ),
        (
            "frame-3.png",
            datetime.datetime(2026, 11, 28, 6, 3, 0),
            (32, 18),
            (90, 140, 190),
        ),
    )
    for file_name, _, image_size, colour in image_files:
        if colour is None:
            (tmp_path / file_name).write_bytes(UNDECODABLE_PIXEL_PAYLOAD)
            continue
        PIL.Image.new("RGB", image_size, colour).save(tmp_path / file_name)
    # The PNG IHDR carries the width and height at bytes 16..24; doctoring them to an
    # unsafe canvas needs the chunk CRC repaired so the header is read, not rejected.
    unsafe_payload = bytearray((tmp_path / "frame-2.png").read_bytes())
    struct.pack_into(">II", unsafe_payload, 16, 200_000, 200_000)
    chunk_length = struct.unpack(">I", unsafe_payload[8:12])[0]
    crc_offset = 12 + 4 + chunk_length
    struct.pack_into(
        ">I",
        unsafe_payload,
        crc_offset,
        zlib.crc32(bytes(unsafe_payload[12:crc_offset])),
    )
    (tmp_path / "frame-2.png").write_bytes(bytes(unsafe_payload))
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
            frame_ev_shifts=(0.0, 0.0, 0.0, 0.0),
            frame_gains=(1.0, 1.0, 1.0, 1.0),
            missing_exposure_count=0,
            clamped_frame_count=0,
            assumed_fixed_aperture=False,
        ),
        slate_frames_per_gap=3,
        total_video_frames=4,
        playback_duration_seconds=0.4,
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

    with caplog.at_level(logging.DEBUG, logger="i2v"):
        result = run_pass2(plan, config, frame_sink)

    debug_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.DEBUG and record.name.startswith("i2v")
    ]
    warning_messages = [
        record.message
        for record in caplog.records
        if record.levelno == logging.WARNING and record.name.startswith("i2v")
    ]
    assert len(debug_messages) == 2
    assert "frame-1.png" in debug_messages[0]
    assert "undecodable image data" in debug_messages[0]
    assert "frame-2.png" in debug_messages[1]
    assert "unsafe image dimensions" in debug_messages[1]
    # One fixed category keeps the end-of-Pass-2 summary a single WARNING whatever
    # mix of failures dropped Source Images.
    assert len(warning_messages) == 1
    assert warning_messages[0].endswith(": 2")
    assert all(str(tmp_path) not in message for message in debug_messages + warning_messages)
    # Dropping both neighbours leaves a three-minute boundary, which is a genuine gap.
    assert frame_sink.first_pixels == [
        (50, 100, 150),
        (20, 20, 20),
        (20, 20, 20),
        (20, 20, 20),
        (90, 140, 190),
    ]
    assert result.emitted_source_frames == 2
    assert result.emitted_gap_slate_frames == 3
    assert result.skipped_decode_count == 2


def test_conform_pads_with_the_configured_pad_backdrop(
    tmp_path: pathlib.Path,
) -> None:
    image_files: tuple[ImageFileSpec, ...] = (
        (
            "frame-0.png",
            datetime.datetime(2026, 11, 28, 6, 0, 0),
            (32, 32),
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
            mismatched_indices=frozenset({0}),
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
        output=OutputConfig(
            output_path=pathlib.Path("/videos/time-lapse.mp4"),
            padding=PadConfig(mode=PadMode.COLOR, color_rgb=(7, 8, 9)),
        ),
        overlays=OverlayConfig(
            timestamp=OverlayPlacement(enabled=False),
            day_dial=OverlayPlacement(enabled=False),
        ),
    )
    frame_sink = CapturingFrameSink()

    run_pass2(plan, config, frame_sink)

    # The portrait frame leaves pillarbox columns, and those must carry the configured
    # solid colour instead of the blurred default backdrop.
    assert frame_sink.first_pixels == [(7, 8, 9), (60, 110, 160)]
