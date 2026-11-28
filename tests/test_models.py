"""Verify the shared domain models, their validation, and the error hierarchy."""

import dataclasses
import datetime
import enum
import pathlib

import pytest

from i2v._errors import (
    AspectMismatchError,
    CadenceInferenceError,
    CliValidationError,
    EncodingError,
    I2vError,
    InsufficientSequenceError,
    InvalidImageError,
)
from i2v._models import (
    AspectMismatchPolicy,
    CadenceAnalysis,
    DimensionPlan,
    DiscoveredFile,
    EncodeResult,
    EncodingConfig,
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
    RenderConfig,
    ResolutionPreset,
    ResolutionSpec,
    ScanConfig,
    ScanResult,
    SequencePlan,
    SourceImageRecord,
    TemporalGap,
    VideoCodec,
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
            OutputConfig(),
            "overwrite",
            True,
            ("output_path", "overwrite", "resolution_spec", "aspect_mismatch", "encoding"),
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
            RenderConfig(scan=ScanConfig(input_dir=pathlib.Path("/tmp/x"))),
            "gaps",
            GapConfig(gap_multiplier=2.0),
            ("scan", "output", "gaps", "exposure", "overlays"),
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
    assert str(offending_path) in str(error)
    assert str(error) == expected_message


def test_render_config_defaults_match_documented_cli_defaults() -> None:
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
