"""Verify the shared domain models, their validation, and the error hierarchy."""

import dataclasses
import datetime
import enum
import fractions
import math
import os
import pathlib

import pytest

from i2v._errors import (
    AspectMismatchError,
    CadenceInferenceError,
    CliValidationError,
    EmptyCaptureScheduleError,
    EncodingError,
    I2vError,
    InsufficientSequenceError,
    InvalidImageError,
    require_output_path,
)
from i2v._models import (
    ASPECT_RATIO_TOLERANCE,
    ASPECT_RATIO_TOLERANCE_FRACTION,
    MAX_DEFAULT_WORKERS,
    MINIMUM_WORKERS,
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    SECONDS_PER_MINUTE,
    AspectMismatchPolicy,
    CadenceAnalysis,
    CaptureWindowRule,
    DimensionPlan,
    DiscoveredFile,
    EncodeResult,
    EncodingConfig,
    ExecutionConfig,
    ExifExposureTags,
    ExposureConfig,
    ExposurePlan,
    FrameDimensions,
    GapConfig,
    GapMode,
    Language,
    OutputConfig,
    OverlayConfig,
    OverlayCorner,
    OverlayPlacement,
    PadConfig,
    PadMode,
    RenderConfig,
    ResolutionPreset,
    ResolutionSpec,
    ScanConfig,
    ScanResult,
    SequencePlan,
    SourceImageRecord,
    TemporalGap,
    VideoCodec,
    WindowConfig,
    are_dimensions_within_aspect_tolerance,
    is_dimensions_within_ratio_tolerance,
    resolve_default_workers,
)


@pytest.mark.parametrize(
    ("member", "expected_value"),
    [
        pytest.param(GapMode.SLATE, "slate", id="gap-mode-slate"),
        pytest.param(GapMode.NONE, "none", id="gap-mode-none"),
        pytest.param(AspectMismatchPolicy.PAD, "pad", id="aspect-mismatch-pad"),
        pytest.param(AspectMismatchPolicy.CROP, "crop", id="aspect-mismatch-crop"),
        pytest.param(AspectMismatchPolicy.FAIL, "fail", id="aspect-mismatch-fail"),
        pytest.param(VideoCodec.H264, "h264", id="video-codec-h264"),
        pytest.param(VideoCodec.H265, "h265", id="video-codec-h265"),
        pytest.param(Language.EN, "en", id="language-en"),
        pytest.param(Language.DE, "de", id="language-de"),
        pytest.param(OverlayCorner.BOTTOM_LEFT, "bottom-left", id="overlay-corner-bottom-left"),
        pytest.param(OverlayCorner.BOTTOM_RIGHT, "bottom-right", id="overlay-corner-bottom-right"),
        pytest.param(OverlayCorner.TOP_LEFT, "top-left", id="overlay-corner-top-left"),
        pytest.param(OverlayCorner.TOP_RIGHT, "top-right", id="overlay-corner-top-right"),
        pytest.param(ResolutionPreset.P720, "720p", id="resolution-preset-720p"),
        pytest.param(ResolutionPreset.P1080, "1080p", id="resolution-preset-1080p"),
        pytest.param(ResolutionPreset.P1440, "1440p", id="resolution-preset-1440p"),
        pytest.param(ResolutionPreset.P4K, "4k", id="resolution-preset-4k"),
        pytest.param(ResolutionPreset.ORIGINAL, "original", id="resolution-preset-original"),
        pytest.param(PadMode.BLUR, "blur", id="pad-mode-blur"),
        pytest.param(PadMode.COLOR, "color", id="pad-mode-color"),
    ],
)
def test_enum_member_has_exact_string_value(member: enum.StrEnum, expected_value: str) -> None:
    assert member.value == expected_value
    assert str(member) == expected_value


@pytest.mark.parametrize(
    ("width", "height"),
    [
        pytest.param(0, 720, id="zero-width"),
        pytest.param(1280, 0, id="zero-height"),
        pytest.param(-1280, 720, id="negative-width"),
        pytest.param(1280, -720, id="negative-height"),
    ],
)
def test_frame_dimensions_rejects_non_positive_edge(width: int, height: int) -> None:
    with pytest.raises(ValueError, match="frame dimensions must be positive"):
        FrameDimensions(width=width, height=height)


@pytest.mark.parametrize(
    (
        "dimensions",
        "expected_aspect_ratio",
        "expected_pixel_area",
        "expected_short_edge",
        "expected_long_edge",
    ),
    [
        pytest.param(
            FrameDimensions(width=3000, height=2000),
            1.5,
            6000000,
            2000,
            3000,
            id="landscape",
        ),
        pytest.param(
            FrameDimensions(width=2000, height=3000),
            0.6666666666666666,
            6000000,
            2000,
            3000,
            id="portrait",
        ),
        pytest.param(
            FrameDimensions(width=1080, height=1080),
            1.0,
            1166400,
            1080,
            1080,
            id="square",
        ),
    ],
)
def test_frame_dimensions_derives_geometry_measures(
    dimensions: FrameDimensions,
    expected_aspect_ratio: float,
    expected_pixel_area: int,
    expected_short_edge: int,
    expected_long_edge: int,
) -> None:
    assert dimensions.aspect_ratio == expected_aspect_ratio
    assert dimensions.pixel_area == expected_pixel_area
    assert dimensions.short_edge == expected_short_edge
    assert dimensions.long_edge == expected_long_edge


@pytest.mark.parametrize(
    ("preset", "explicit_dimensions"),
    [
        pytest.param(None, None, id="neither-preset-nor-explicit"),
        pytest.param(
            ResolutionPreset.P1080,
            FrameDimensions(width=1920, height=1080),
            id="both-preset-and-explicit",
        ),
    ],
)
def test_resolution_spec_requires_exactly_one_dimension_source(
    preset: ResolutionPreset | None,
    explicit_dimensions: FrameDimensions | None,
) -> None:
    with pytest.raises(ValueError, match="requires exactly one of preset or explicit_dimensions"):
        ResolutionSpec(preset=preset, explicit_dimensions=explicit_dimensions)


@pytest.mark.parametrize(
    ("width", "height", "expected_message_pattern"),
    [
        pytest.param(1279, 720, "needs even dimensions of at least", id="odd-width"),
        pytest.param(1280, 719, "needs even dimensions of at least", id="odd-height"),
        pytest.param(1, 720, "needs even dimensions of at least", id="one-pixel-width"),
        pytest.param(1280, 1, "needs even dimensions of at least", id="one-pixel-height"),
        pytest.param(0, 720, "frame dimensions must be positive", id="zero-width"),
        pytest.param(1280, 0, "frame dimensions must be positive", id="zero-height"),
    ],
)
def test_resolution_spec_rejects_uncodable_explicit_dimensions(
    width: int,
    height: int,
    expected_message_pattern: str,
) -> None:
    with pytest.raises(ValueError, match=expected_message_pattern):
        ResolutionSpec(explicit_dimensions=FrameDimensions(width=width, height=height))


@pytest.mark.parametrize(
    ("resolution_spec", "expected_preset", "expected_explicit_dimensions"),
    [
        pytest.param(
            ResolutionSpec(preset=ResolutionPreset.P1440),
            ResolutionPreset.P1440,
            None,
            id="preset-only",
        ),
        pytest.param(
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=2560, height=1440)),
            None,
            FrameDimensions(width=2560, height=1440),
            id="even-explicit-only",
        ),
        pytest.param(
            ResolutionSpec(explicit_dimensions=FrameDimensions(width=2, height=2)),
            None,
            FrameDimensions(width=2, height=2),
            id="smallest-even-explicit",
        ),
    ],
)
def test_resolution_spec_accepts_one_valid_dimension_source(
    resolution_spec: ResolutionSpec,
    expected_preset: ResolutionPreset | None,
    expected_explicit_dimensions: FrameDimensions | None,
) -> None:
    assert resolution_spec.preset == expected_preset
    assert resolution_spec.explicit_dimensions == expected_explicit_dimensions


@pytest.mark.parametrize(
    "capture_local_time",
    [
        pytest.param(
            datetime.datetime(2024, 6, 1, 12, 0, tzinfo=datetime.UTC),
            id="utc-aware",
        ),
        pytest.param(
            datetime.datetime(
                2024,
                6,
                1,
                12,
                0,
                tzinfo=datetime.timezone(datetime.timedelta(hours=2)),
            ),
            id="offset-aware",
        ),
    ],
)
def test_source_image_record_rejects_timezone_aware_capture_time(
    capture_local_time: datetime.datetime,
) -> None:
    with pytest.raises(ValueError, match="capture_local_time must be a naive camera wall-clock"):
        SourceImageRecord(
            path=pathlib.Path("/photos/IMG_0001.jpg"),
            relative_posix_path="IMG_0001.jpg",
            capture_local_time=capture_local_time,
            oriented_dimensions=FrameDimensions(width=3000, height=2000),
        )


@pytest.mark.parametrize(
    ("capture_offset", "expected_instant_utc"),
    [
        pytest.param(None, None, id="no-offset"),
        pytest.param(
            datetime.timedelta(0),
            datetime.datetime(2024, 6, 1, 12, 0, tzinfo=datetime.UTC),
            id="zero-offset",
        ),
        pytest.param(
            datetime.timedelta(hours=2),
            datetime.datetime(2024, 6, 1, 10, 0, tzinfo=datetime.UTC),
            id="plus-two-hours-offset",
        ),
        pytest.param(
            datetime.timedelta(hours=-5),
            datetime.datetime(2024, 6, 1, 17, 0, tzinfo=datetime.UTC),
            id="minus-five-hours-offset",
        ),
    ],
)
def test_capture_instant_utc_applies_capture_offset(
    capture_offset: datetime.timedelta | None,
    expected_instant_utc: datetime.datetime | None,
) -> None:
    record = SourceImageRecord(
        path=pathlib.Path("/photos/IMG_0002.jpg"),
        relative_posix_path="IMG_0002.jpg",
        capture_local_time=datetime.datetime(2024, 6, 1, 12, 0),
        oriented_dimensions=FrameDimensions(width=3000, height=2000),
        capture_offset=capture_offset,
    )

    assert record.capture_instant_utc == expected_instant_utc


@pytest.mark.parametrize(
    ("capture_local_time", "capture_offset", "expected_instant_utc"),
    [
        pytest.param(
            datetime.datetime(2024, 10, 27, 1, 30),
            datetime.timedelta(hours=2),
            datetime.datetime(2024, 10, 26, 23, 30, tzinfo=datetime.UTC),
            id="before-dst-end-summer-offset",
        ),
        pytest.param(
            datetime.datetime(2024, 10, 27, 2, 30),
            datetime.timedelta(hours=1),
            datetime.datetime(2024, 10, 27, 1, 30, tzinfo=datetime.UTC),
            id="after-dst-end-winter-offset",
        ),
    ],
)
def test_capture_instant_utc_stays_true_across_dst_offset_change(
    capture_local_time: datetime.datetime,
    capture_offset: datetime.timedelta,
    expected_instant_utc: datetime.datetime,
) -> None:
    record = SourceImageRecord(
        path=pathlib.Path("/photos/IMG_0003.jpg"),
        relative_posix_path="IMG_0003.jpg",
        capture_local_time=capture_local_time,
        oriented_dimensions=FrameDimensions(width=3000, height=2000),
        capture_offset=capture_offset,
    )

    assert record.capture_instant_utc == expected_instant_utc


@pytest.mark.parametrize(
    ("record", "field_name", "replacement_value", "expected_slots"),
    [
        pytest.param(
            FrameDimensions(width=1920, height=1080),
            "width",
            1280,
            ("width", "height"),
            id="frame-dimensions",
        ),
        pytest.param(
            ResolutionSpec(preset=ResolutionPreset.P720),
            "preset",
            ResolutionPreset.P1080,
            ("preset", "explicit_dimensions"),
            id="resolution-spec",
        ),
        pytest.param(
            ScanConfig(input_dir=pathlib.Path("/tmp/x")),
            "recursive",
            False,
            ("input_dir", "recursive", "skip_invalid", "dry_run"),
            id="scan-config",
        ),
        pytest.param(
            EncodingConfig(),
            "fps",
            24.0,
            ("fps", "codec", "crf"),
            id="encoding-config",
        ),
        pytest.param(
            PadConfig(),
            "mode",
            PadMode.COLOR,
            ("mode", "color_rgb"),
            id="pad-config",
        ),
        pytest.param(
            OutputConfig(),
            "overwrite",
            True,
            (
                "output_path",
                "overwrite",
                "resolution_spec",
                "aspect_mismatch",
                "encoding",
                "padding",
            ),
            id="output-config",
        ),
        pytest.param(
            GapConfig(),
            "gap_multiplier",
            2.0,
            ("configured_cadence", "gap_multiplier", "gap_mode", "gap_slate_seconds"),
            id="gap-config",
        ),
        pytest.param(
            ExposureConfig(),
            "max_ev_shift",
            6.0,
            ("normalize_exposure", "max_ev_shift"),
            id="exposure-config",
        ),
        pytest.param(
            OverlayPlacement(),
            "scale",
            2.0,
            ("enabled", "position", "scale"),
            id="overlay-placement",
        ),
        pytest.param(
            OverlayConfig(),
            "language",
            Language.DE,
            ("language", "timestamp", "day_dial"),
            id="overlay-config",
        ),
        pytest.param(
            CaptureWindowRule(
                raw_expression="mon-fri 08:00-18:00",
                canonical_expression="mon-fri 08:00-18:00",
                weekdays=frozenset({0, 1, 2, 3, 4}),
                start_minute=480,
                end_minute=1080,
            ),
            "start_minute",
            600,
            (
                "raw_expression",
                "canonical_expression",
                "weekdays",
                "start_minute",
                "end_minute",
            ),
            id="capture-window-rule",
        ),
        pytest.param(
            WindowConfig(),
            "skip_rules",
            (),
            ("take_rules", "skip_rules"),
            id="window-config",
        ),
        pytest.param(
            ExecutionConfig(workers=4),
            "no_progress",
            True,
            ("workers", "no_progress"),
            id="execution-config",
        ),
        pytest.param(
            RenderConfig(scan=ScanConfig(input_dir=pathlib.Path("/tmp/x"))),
            "gaps",
            GapConfig(gap_multiplier=2.0),
            ("scan", "output", "gaps", "exposure", "overlays", "windows", "execution"),
            id="render-config",
        ),
        pytest.param(
            DiscoveredFile(
                path=pathlib.Path("/photos/IMG_0001.jpg"),
                relative_posix_path="IMG_0001.jpg",
            ),
            "relative_posix_path",
            "renamed.jpg",
            ("path", "relative_posix_path"),
            id="discovered-file",
        ),
        pytest.param(
            ExifExposureTags(),
            "iso_speed",
            400.0,
            ("exposure_time_seconds", "f_number", "iso_speed"),
            id="exif-exposure-tags",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/IMG_0004.jpg"),
                relative_posix_path="IMG_0004.jpg",
                capture_local_time=datetime.datetime(2024, 6, 1, 12, 0),
                oriented_dimensions=FrameDimensions(width=3000, height=2000),
            ),
            "relative_posix_path",
            "renamed.jpg",
            (
                "path",
                "relative_posix_path",
                "capture_local_time",
                "oriented_dimensions",
                "capture_offset",
                "exposure_tags",
            ),
            id="source-image-record",
        ),
        pytest.param(
            ScanResult(records=(), skipped_invalid_count=0),
            "skipped_invalid_count",
            1,
            ("records", "skipped_invalid_count"),
            id="scan-result",
        ),
        pytest.param(
            TemporalGap(
                before_index=1,
                previous_local_time=datetime.datetime(2024, 6, 1, 12, 0),
                next_local_time=datetime.datetime(2024, 6, 1, 12, 5),
                skipped_duration=datetime.timedelta(minutes=5),
            ),
            "before_index",
            2,
            ("before_index", "previous_local_time", "next_local_time", "skipped_duration"),
            id="temporal-gap",
        ),
        pytest.param(
            CadenceAnalysis(
                capture_cadence=datetime.timedelta(seconds=5),
                cadence_is_configured=False,
                temporal_gaps=(),
            ),
            "cadence_is_configured",
            True,
            ("capture_cadence", "cadence_is_configured", "temporal_gaps"),
            id="cadence-analysis",
        ),
        pytest.param(
            DimensionPlan(
                output_dimensions=FrameDimensions(width=1280, height=720),
                dominant_aspect_ratio=1.7777777777777777,
                target_aspect_ratio=1.7777777777777777,
                mismatched_indices=frozenset(),
            ),
            "dominant_aspect_ratio",
            1.5,
            (
                "output_dimensions",
                "dominant_aspect_ratio",
                "target_aspect_ratio",
                "mismatched_indices",
            ),
            id="dimension-plan",
        ),
        pytest.param(
            ExposurePlan(
                enabled=False,
                reference_exposure_ev=None,
                frame_ev_shifts=(),
                frame_gains=(),
                missing_exposure_count=0,
                clamped_frame_count=0,
                assumed_fixed_aperture=False,
            ),
            "missing_exposure_count",
            1,
            (
                "enabled",
                "reference_exposure_ev",
                "frame_ev_shifts",
                "frame_gains",
                "missing_exposure_count",
                "clamped_frame_count",
                "assumed_fixed_aperture",
            ),
            id="exposure-plan",
        ),
        pytest.param(
            SequencePlan(
                sorted_records=(),
                skipped_invalid_count=0,
                cadence_analysis=CadenceAnalysis(
                    capture_cadence=None,
                    cadence_is_configured=False,
                    temporal_gaps=(),
                ),
                dimension_plan=DimensionPlan(
                    output_dimensions=FrameDimensions(width=1280, height=720),
                    dominant_aspect_ratio=1.7777777777777777,
                    target_aspect_ratio=1.7777777777777777,
                    mismatched_indices=frozenset(),
                ),
                exposure_plan=ExposurePlan(
                    enabled=False,
                    reference_exposure_ev=None,
                    frame_ev_shifts=(),
                    frame_gains=(),
                    missing_exposure_count=0,
                    clamped_frame_count=0,
                    assumed_fixed_aperture=False,
                ),
                slate_frames_per_gap=0,
                total_video_frames=0,
                playback_duration_seconds=0.0,
            ),
            "total_video_frames",
            1,
            (
                "sorted_records",
                "skipped_invalid_count",
                "cadence_analysis",
                "dimension_plan",
                "exposure_plan",
                "slate_frames_per_gap",
                "total_video_frames",
                "playback_duration_seconds",
                "filtered_window_count",
            ),
            id="sequence-plan",
        ),
        pytest.param(
            EncodeResult(
                emitted_source_frames=0,
                emitted_gap_slate_frames=0,
                total_emitted_frames=0,
                skipped_decode_count=0,
                output_path=pathlib.Path("/tmp/out.mp4"),
            ),
            "skipped_decode_count",
            1,
            (
                "emitted_source_frames",
                "emitted_gap_slate_frames",
                "total_emitted_frames",
                "skipped_decode_count",
                "output_path",
            ),
            id="encode-result",
        ),
    ],
)
def test_record_is_frozen_and_slotted(
    record: object,
    field_name: str,
    replacement_value: object,
    expected_slots: tuple[str, ...],
) -> None:
    assert not hasattr(record, "__dict__")
    assert vars(type(record))["__slots__"] == expected_slots
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(record, field_name, replacement_value)


@pytest.mark.parametrize(
    ("error", "expected_exit_code"),
    [
        pytest.param(I2vError("unexpected pipeline failure"), 1, id="base-i2v-error"),
        pytest.param(CliValidationError("invalid --fps value"), 2, id="cli-validation"),
        pytest.param(
            InvalidImageError(pathlib.Path("/photos/broken.jpg"), "cannot read image header"),
            1,
            id="invalid-image",
        ),
        pytest.param(
            InsufficientSequenceError("only 1 valid Source Image remains"),
            1,
            id="insufficient-sequence",
        ),
        pytest.param(
            CadenceInferenceError("inferred Capture Cadence is not positive"),
            1,
            id="cadence-inference",
        ),
        pytest.param(
            AspectMismatchError("aspect ratio mismatch under the fail policy"),
            1,
            id="aspect-mismatch",
        ),
        pytest.param(
            EmptyCaptureScheduleError("Capture Windows leave zero active minutes"),
            1,
            id="empty-capture-schedule",
        ),
        pytest.param(EncodingError("ffmpeg exited with status 1"), 1, id="encoding"),
    ],
)
def test_error_subclass_carries_documented_exit_code(
    error: I2vError,
    expected_exit_code: int,
) -> None:
    assert isinstance(error, I2vError)
    assert isinstance(error, Exception)
    assert error.exit_code == expected_exit_code


@pytest.mark.parametrize(
    ("offending_path", "reason", "expected_message"),
    [
        pytest.param(
            pathlib.Path("/photos/corrupt/IMG_0007.jpg"),
            "cannot decode pixel data",
            "cannot decode pixel data: /photos/corrupt/IMG_0007.jpg",
            id="corrupt-jpeg",
        ),
    ],
)
def test_invalid_image_error_names_offending_path(
    offending_path: pathlib.Path,
    reason: str,
    expected_message: str,
) -> None:
    error = InvalidImageError(offending_path, reason)

    assert error.offending_path == offending_path
    assert error.reason == reason
    assert reason in str(error)
    assert str(offending_path) in str(error)
    assert str(error) == expected_message


def test_render_config_defaults_match_documented_cli_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 4)

    render_config = RenderConfig(scan=ScanConfig(input_dir=pathlib.Path("/tmp/x")))

    assert render_config.scan == ScanConfig(
        input_dir=pathlib.Path("/tmp/x"),
        recursive=True,
        skip_invalid=False,
        dry_run=False,
    )
    assert render_config.output == OutputConfig(
        output_path=None,
        overwrite=False,
        resolution_spec=ResolutionSpec(preset=ResolutionPreset.P720),
        aspect_mismatch=AspectMismatchPolicy.PAD,
        encoding=EncodingConfig(fps=10.0, codec=VideoCodec.H264, crf=23),
        padding=PadConfig(mode=PadMode.BLUR, color_rgb=(0, 0, 0)),
    )
    assert render_config.gaps == GapConfig(
        configured_cadence=None,
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
        gap_slate_seconds=2.0,
    )
    assert render_config.exposure == ExposureConfig(normalize_exposure=False, max_ev_shift=4.0)
    assert render_config.overlays == OverlayConfig(
        language=Language.EN,
        timestamp=OverlayPlacement(
            enabled=True,
            position=OverlayCorner.BOTTOM_LEFT,
            scale=1.0,
        ),
        day_dial=OverlayPlacement(
            enabled=True,
            position=OverlayCorner.BOTTOM_RIGHT,
            scale=1.0,
        ),
    )
    assert render_config.windows == WindowConfig(take_rules=(), skip_rules=())
    assert render_config.execution == ExecutionConfig(workers=4, no_progress=False)


def test_sequence_plan_defaults_to_zero_filtered_windows() -> None:
    plan = SequencePlan(
        sorted_records=(),
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=None,
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=FrameDimensions(width=1280, height=720),
            dominant_aspect_ratio=1.7777777777777777,
            target_aspect_ratio=1.7777777777777777,
            mismatched_indices=frozenset(),
        ),
        exposure_plan=ExposurePlan(
            enabled=False,
            reference_exposure_ev=None,
            frame_ev_shifts=(),
            frame_gains=(),
            missing_exposure_count=0,
            clamped_frame_count=0,
            assumed_fixed_aperture=False,
        ),
        slate_frames_per_gap=0,
        total_video_frames=0,
        playback_duration_seconds=0.0,
    )

    assert plan.filtered_window_count == 0


@pytest.mark.parametrize(
    ("constant_value", "expected_value"),
    [
        pytest.param(SECONDS_PER_MINUTE, 60, id="seconds-per-minute"),
        pytest.param(SECONDS_PER_HOUR, 3600, id="seconds-per-hour"),
        pytest.param(SECONDS_PER_DAY, 86400, id="seconds-per-day"),
        pytest.param(ASPECT_RATIO_TOLERANCE, 0.005, id="aspect-ratio-tolerance"),
        pytest.param(
            ASPECT_RATIO_TOLERANCE_FRACTION,
            fractions.Fraction(5, 1000),
            id="aspect-ratio-tolerance-fraction",
        ),
        pytest.param(MAX_DEFAULT_WORKERS, 8, id="max-default-workers"),
        pytest.param(MINIMUM_WORKERS, 1, id="minimum-workers"),
    ],
)
def test_shared_constant_pins_documented_value(
    constant_value: object,
    expected_value: object,
) -> None:
    assert constant_value == expected_value


@pytest.mark.parametrize(
    ("reported_cpu_count", "expected_workers"),
    [
        pytest.param(1, 1, id="single-core"),
        pytest.param(4, 4, id="four-cores"),
        pytest.param(8, 8, id="eight-cores-at-the-ceiling"),
        pytest.param(16, 8, id="sixteen-cores-clamped"),
        pytest.param(0, 1, id="zero-cores-falls-back"),
        pytest.param(-4, 1, id="negative-cores-falls-back"),
    ],
)
def test_resolve_default_workers_clamps_and_falls_back(
    reported_cpu_count: int,
    expected_workers: int,
) -> None:
    assert resolve_default_workers(reported_cpu_count) == expected_workers


def test_resolve_default_workers_probes_the_host_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 6)

    assert resolve_default_workers() == 6


def test_resolve_default_workers_falls_back_when_the_host_cpu_count_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: None)

    assert resolve_default_workers() == MINIMUM_WORKERS


@pytest.mark.parametrize(
    ("reported_cpu_count", "expected_workers"),
    [
        pytest.param(4, 4, id="four-cores"),
        pytest.param(16, 8, id="sixteen-cores-clamped"),
        pytest.param(None, 1, id="unknown-cpu-count-falls-back"),
    ],
)
def test_render_config_execution_workers_follows_the_runtime_cpu_count(
    monkeypatch: pytest.MonkeyPatch,
    reported_cpu_count: int | None,
    expected_workers: int,
) -> None:
    def report_reported_cpu_count() -> int | None:
        return reported_cpu_count

    monkeypatch.setattr(os, "cpu_count", report_reported_cpu_count)

    render_config = RenderConfig(scan=ScanConfig(input_dir=pathlib.Path("/tmp/x")))

    assert render_config.execution.workers == expected_workers


def test_pad_config_defaults_to_a_blurred_black_backdrop() -> None:
    pad_config = PadConfig()

    assert pad_config == PadConfig(mode=PadMode.BLUR, color_rgb=(0, 0, 0))


@pytest.mark.parametrize(
    ("color_rgb",),
    [
        pytest.param((255, 255, 255), id="opaque-white"),
        pytest.param((18, 52, 86), id="custom-hex-colour"),
    ],
)
def test_pad_config_accepts_an_eight_bit_srgb_colour(color_rgb: tuple[int, int, int]) -> None:
    pad_config = PadConfig(mode=PadMode.COLOR, color_rgb=color_rgb)

    assert pad_config.color_rgb == color_rgb


@pytest.mark.parametrize(
    ("color_rgb",),
    [
        pytest.param((-1, 0, 0), id="negative-red"),
        pytest.param((0, 256, 0), id="green-above-eight-bits"),
        pytest.param((0, 0, 1000), id="blue-above-eight-bits"),
    ],
)
def test_pad_config_rejects_an_out_of_range_channel(color_rgb: tuple[int, int, int]) -> None:
    with pytest.raises(ValueError, match="pad color channels must be 8-bit sRGB values"):
        PadConfig(mode=PadMode.COLOR, color_rgb=color_rgb)


@pytest.mark.parametrize(
    ("raw_expression", "canonical_expression", "weekdays", "start_minute", "end_minute"),
    [
        pytest.param(
            "MON-fri 08:00-18:00",
            "mon-fri 08:00-18:00",
            frozenset({0, 1, 2, 3, 4}),
            480,
            1080,
            id="weekday-daytime-range",
        ),
        pytest.param(
            "mon-sun",
            "00:00-24:00",
            frozenset(range(7)),
            0,
            1440,
            id="every-day-full-day",
        ),
        pytest.param(
            "sun 22:00-06:00",
            "sun 22:00-06:00",
            frozenset({6}),
            1320,
            360,
            id="sunday-overnight-wrap",
        ),
        pytest.param(
            "mon,wed,sat 23:59-24:00",
            "mon,wed,sat 23:59-24:00",
            frozenset({0, 2, 5}),
            1439,
            1440,
            id="last-minute-of-the-day",
        ),
    ],
)
def test_capture_window_rule_accepts_a_valid_weekly_span(
    raw_expression: str,
    canonical_expression: str,
    weekdays: frozenset[int],
    start_minute: int,
    end_minute: int,
) -> None:
    rule = CaptureWindowRule(
        raw_expression=raw_expression,
        canonical_expression=canonical_expression,
        weekdays=weekdays,
        start_minute=start_minute,
        end_minute=end_minute,
    )

    assert rule.raw_expression == raw_expression
    assert rule.canonical_expression == canonical_expression
    assert rule.weekdays == weekdays
    assert rule.start_minute == start_minute
    assert rule.end_minute == end_minute


@pytest.mark.parametrize(
    ("weekdays", "start_minute", "end_minute", "raw_expression", "expected_message_pattern"),
    [
        pytest.param(
            frozenset({7}),
            480,
            1080,
            "day7 08:00-18:00",
            "weekdays must lie in 0..6",
            id="weekday-seven",
        ),
        pytest.param(
            frozenset({-1}),
            480,
            1080,
            "day-1 08:00-18:00",
            "weekdays must lie in 0..6",
            id="weekday-minus-one",
        ),
        pytest.param(
            frozenset({0}),
            -1,
            1080,
            "mon -1:00-18:00",
            "start_minute must lie in 0..1439",
            id="negative-start",
        ),
        pytest.param(
            frozenset({0}),
            1440,
            1080,
            "mon 24:00-18:00",
            "start_minute must lie in 0..1439",
            id="start-at-midnight",
        ),
        pytest.param(
            frozenset({0}),
            480,
            -1,
            "mon 08:00--1:00",
            "end_minute must lie in 0..1440",
            id="negative-end",
        ),
        pytest.param(
            frozenset({0}),
            480,
            1441,
            "mon 08:00-24:01",
            "end_minute must lie in 0..1440",
            id="end-past-midnight",
        ),
        pytest.param(
            frozenset({0}),
            480,
            480,
            "mon 08:00-08:00",
            "start_minute and end_minute must differ",
            id="empty-span",
        ),
    ],
)
def test_capture_window_rule_rejects_an_invalid_weekly_span(
    weekdays: frozenset[int],
    start_minute: int,
    end_minute: int,
    raw_expression: str,
    expected_message_pattern: str,
) -> None:
    with pytest.raises(ValueError, match=expected_message_pattern):
        CaptureWindowRule(
            raw_expression=raw_expression,
            canonical_expression=raw_expression,
            weekdays=weekdays,
            start_minute=start_minute,
            end_minute=end_minute,
        )


def test_window_config_reports_whether_any_rule_is_configured() -> None:
    take_rule = CaptureWindowRule(
        raw_expression="mon-fri 08:00-18:00",
        canonical_expression="mon-fri 08:00-18:00",
        weekdays=frozenset({0, 1, 2, 3, 4}),
        start_minute=480,
        end_minute=1080,
    )
    skip_rule = CaptureWindowRule(
        raw_expression="sat-sun",
        canonical_expression="sat-sun",
        weekdays=frozenset({5, 6}),
        start_minute=0,
        end_minute=1440,
    )

    assert not WindowConfig().is_configured
    assert WindowConfig(take_rules=(take_rule,)).is_configured
    assert WindowConfig(skip_rules=(skip_rule,)).is_configured
    assert not WindowConfig(take_rules=(), skip_rules=()).is_configured


def test_execution_config_defaults_to_the_resolved_worker_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 12)

    execution_config = ExecutionConfig()

    assert execution_config == ExecutionConfig(workers=MAX_DEFAULT_WORKERS, no_progress=False)


@pytest.mark.parametrize(
    ("workers",),
    [
        pytest.param(0, id="zero-workers"),
        pytest.param(-3, id="negative-workers"),
    ],
)
def test_execution_config_rejects_fewer_than_one_worker(workers: int) -> None:
    with pytest.raises(ValueError, match="workers must be at least 1"):
        ExecutionConfig(workers=workers)


@pytest.mark.parametrize(
    ("first", "second", "expected_within_tolerance"),
    [
        pytest.param(
            FrameDimensions(width=3000, height=2000),
            FrameDimensions(width=3000, height=2000),
            True,
            id="identical-landscape",
        ),
        pytest.param(
            FrameDimensions(width=3015, height=2000),
            FrameDimensions(width=1500, height=1000),
            True,
            id="exact-half-percent-boundary",
        ),
        pytest.param(
            FrameDimensions(width=1500, height=1000),
            FrameDimensions(width=3015, height=2000),
            True,
            id="exact-half-percent-boundary-reversed",
        ),
        pytest.param(
            FrameDimensions(width=3016, height=2000),
            FrameDimensions(width=1500, height=1000),
            False,
            id="just-past-half-percent",
        ),
        pytest.param(
            FrameDimensions(width=1500, height=1000),
            FrameDimensions(width=3016, height=2000),
            False,
            id="just-past-half-percent-reversed",
        ),
        pytest.param(
            FrameDimensions(width=200, height=300),
            FrameDimensions(width=201, height=300),
            True,
            id="repeating-portrait-boundary",
        ),
        pytest.param(
            FrameDimensions(width=201, height=300),
            FrameDimensions(width=200, height=300),
            True,
            id="repeating-portrait-boundary-reversed",
        ),
        pytest.param(
            FrameDimensions(width=1600, height=300),
            FrameDimensions(width=1608, height=300),
            True,
            id="wide-crop-boundary",
        ),
        pytest.param(
            FrameDimensions(width=3000, height=300),
            FrameDimensions(width=3015, height=300),
            True,
            id="panorama-boundary",
        ),
        pytest.param(
            FrameDimensions(width=1920, height=1080),
            FrameDimensions(width=3000, height=2000),
            False,
            id="sixteen-by-nine-against-three-by-two",
        ),
    ],
)
def test_are_dimensions_within_aspect_tolerance_compares_symmetrically(
    first: FrameDimensions,
    second: FrameDimensions,
    expected_within_tolerance: bool,
) -> None:
    assert are_dimensions_within_aspect_tolerance(first, second) is expected_within_tolerance
    assert are_dimensions_within_aspect_tolerance(second, first) is expected_within_tolerance


@pytest.mark.parametrize(
    ("dimensions", "reference_ratio", "expected_within_tolerance"),
    [
        pytest.param(
            FrameDimensions(width=1500, height=1000),
            1.5,
            True,
            id="exact-target-ratio",
        ),
        pytest.param(
            FrameDimensions(width=3015, height=2000),
            1.5,
            True,
            id="exact-half-percent-boundary",
        ),
        pytest.param(
            FrameDimensions(width=3016, height=2000),
            1.5,
            False,
            id="just-past-half-percent",
        ),
        pytest.param(
            FrameDimensions(width=200, height=300),
            201 / 300,
            True,
            id="repeating-portrait-boundary",
        ),
        pytest.param(
            FrameDimensions(width=1600, height=300),
            1608 / 300,
            True,
            id="wide-crop-boundary",
        ),
        pytest.param(
            FrameDimensions(width=3000, height=300),
            3015 / 300,
            True,
            id="panorama-boundary",
        ),
        pytest.param(
            FrameDimensions(width=1280, height=720),
            16 / 9,
            True,
            id="sixteen-by-nine-preset",
        ),
        pytest.param(
            FrameDimensions(width=1920, height=1080),
            1.5,
            False,
            id="sixteen-by-nine-against-three-by-two",
        ),
    ],
)
def test_is_dimensions_within_ratio_tolerance_matches_the_reference_ratio(
    dimensions: FrameDimensions,
    reference_ratio: float,
    expected_within_tolerance: bool,
) -> None:
    assert (
        is_dimensions_within_ratio_tolerance(dimensions, reference_ratio)
        is expected_within_tolerance
    )


@pytest.mark.parametrize(
    ("reference_ratio",),
    [
        pytest.param(math.nan, id="not-a-number"),
        pytest.param(math.inf, id="positive-infinity"),
        pytest.param(-math.inf, id="negative-infinity"),
        pytest.param(0.0, id="zero"),
        pytest.param(-1.5, id="negative"),
    ],
)
def test_is_dimensions_within_ratio_tolerance_rejects_an_unusable_reference_ratio(
    reference_ratio: float,
) -> None:
    with pytest.raises(ValueError, match="reference aspect ratio must be a finite positive"):
        is_dimensions_within_ratio_tolerance(
            FrameDimensions(width=1920, height=1080),
            reference_ratio,
        )


def test_require_output_path_returns_the_declared_path() -> None:
    declared_path = pathlib.Path("/videos/timelapse.mp4")

    assert require_output_path(declared_path) == declared_path


def test_require_output_path_rejects_a_render_configuration_without_one() -> None:
    with pytest.raises(CliValidationError, match="encoding requires an output path"):
        require_output_path(None)
