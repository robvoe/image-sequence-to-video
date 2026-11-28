"""Define the frozen domain models shared across the Pass 1 and Pass 2 stages."""

import dataclasses
import datetime
import enum
import pathlib
import typing

# yuv420p stores chroma on a 2x2 grid, so every output dimension must be an even
# number of pixels and the smallest encodable canvas is 2x2 pixels.
MIN_EXPLICIT_DIMENSION_PIXELS = 2
EVEN_PIXEL_ALIGNMENT = 2


class GapMode(enum.StrEnum):
    """Select how Temporal Gaps affect the emitted video."""

    SLATE = "slate"
    NONE = "none"


class AspectMismatchPolicy(enum.StrEnum):
    """Select how Source Images deviating from the target aspect ratio are conformed."""

    PAD = "pad"
    CROP = "crop"
    FAIL = "fail"


class VideoCodec(enum.StrEnum):
    """Select the video codec written into the `.mp4` container."""

    H264 = "h264"
    H265 = "h265"


class Language(enum.StrEnum):
    """Select the localization language for Timestamp Overlays and Gap Slates."""

    EN = "en"
    DE = "de"


class OverlayCorner(enum.StrEnum):
    """Select the screen corner an overlay is anchored to."""

    BOTTOM_LEFT = "bottom-left"
    BOTTOM_RIGHT = "bottom-right"
    TOP_LEFT = "top-left"
    TOP_RIGHT = "top-right"


class ResolutionPreset(enum.StrEnum):
    """Select a named output resolution preset."""

    P720 = "720p"
    P1080 = "1080p"
    P1440 = "1440p"
    P4K = "4k"
    ORIGINAL = "original"


@dataclasses.dataclass(frozen=True, slots=True)
class FrameDimensions:
    """Describe a frame's pixel dimensions and derived geometry measures."""

    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(
                f"frame dimensions must be positive, received {self.width}x{self.height}"
            )

    @property
    def aspect_ratio(self) -> float:
        """Return the width-to-height ratio."""
        return self.width / self.height

    @property
    def pixel_area(self) -> int:
        """Return the pixel count of the frame."""
        return self.width * self.height

    @property
    def short_edge(self) -> int:
        """Return the shorter pixel edge."""
        return min(self.width, self.height)

    @property
    def long_edge(self) -> int:
        """Return the longer pixel edge."""
        return max(self.width, self.height)


def _is_encodable_dimension(pixel_count: int) -> bool:
    """Return whether a pixel count is an even dimension of at least two pixels."""
    return pixel_count >= MIN_EXPLICIT_DIMENSION_PIXELS and pixel_count % EVEN_PIXEL_ALIGNMENT == 0


@dataclasses.dataclass(frozen=True, slots=True)
class ResolutionSpec:
    """Specify the output resolution as a named preset or explicit dimensions."""

    preset: ResolutionPreset | None = None
    explicit_dimensions: FrameDimensions | None = None

    def __post_init__(self) -> None:
        if (self.preset is None) == (self.explicit_dimensions is None):
            raise ValueError("ResolutionSpec requires exactly one of preset or explicit_dimensions")
        explicit_dimensions = self.explicit_dimensions
        if explicit_dimensions is None:
            return
        if not (
            _is_encodable_dimension(explicit_dimensions.width)
            and _is_encodable_dimension(explicit_dimensions.height)
        ):
            raise ValueError(
                f"explicit resolution needs even dimensions of at least "
                f"{MIN_EXPLICIT_DIMENSION_PIXELS} px, received "
                f"{explicit_dimensions.width}x{explicit_dimensions.height}"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class ScanConfig:
    """Configure Pass 1 directory discovery and invalid-file handling."""

    input_dir: pathlib.Path
    recursive: bool = True
    skip_invalid: bool = False
    dry_run: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class EncodingConfig:
    """Configure playback frame rate and video compression."""

    fps: float = 10.0
    codec: VideoCodec = VideoCodec.H264
    crf: int = 23


@dataclasses.dataclass(frozen=True, slots=True)
class OutputConfig:
    """Configure the output destination, resolution, and aspect handling."""

    output_path: pathlib.Path | None = None
    overwrite: bool = False
    resolution_spec: ResolutionSpec = ResolutionSpec(preset=ResolutionPreset.P720)
    aspect_mismatch: AspectMismatchPolicy = AspectMismatchPolicy.PAD
    encoding: EncodingConfig = EncodingConfig()


@dataclasses.dataclass(frozen=True, slots=True)
class GapConfig:
    """Configure Capture Cadence override and Temporal Gap rendering."""

    configured_cadence: datetime.timedelta | None = None
    gap_multiplier: float = 1.5
    gap_mode: GapMode = GapMode.SLATE
    gap_slate_seconds: float = 2.0


@dataclasses.dataclass(frozen=True, slots=True)
class ExposureConfig:
    """Configure opt-in Exposure Normalization and its EV clamp."""

    normalize_exposure: bool = False
    max_ev_shift: float = 4.0


@dataclasses.dataclass(frozen=True, slots=True)
class OverlayPlacement:
    """Configure one overlay's visibility, corner, and relative scale."""

    enabled: bool = True
    position: OverlayCorner = OverlayCorner.BOTTOM_LEFT
    scale: float = 1.0


@dataclasses.dataclass(frozen=True, slots=True)
class OverlayConfig:
    """Configure overlay localization and the Timestamp Overlay and Day-Progress Dial."""

    language: Language = Language.EN
    timestamp: OverlayPlacement = OverlayPlacement(
        enabled=True,
        position=OverlayCorner.BOTTOM_LEFT,
        scale=1.0,
    )
    day_dial: OverlayPlacement = OverlayPlacement(
        enabled=True,
        position=OverlayCorner.BOTTOM_RIGHT,
        scale=1.0,
    )


@dataclasses.dataclass(frozen=True, slots=True)
class RenderConfig:
    """Bundle every configuration sub-holder for one render run."""

    scan: ScanConfig
    output: OutputConfig = OutputConfig()
    gaps: GapConfig = GapConfig()
    exposure: ExposureConfig = ExposureConfig()
    overlays: OverlayConfig = OverlayConfig()


@dataclasses.dataclass(frozen=True, slots=True)
class DiscoveredFile:
    """Identify a candidate image file found by Pass 1 discovery."""

    path: pathlib.Path
    relative_posix_path: str


@dataclasses.dataclass(frozen=True, slots=True)
class ExifExposureTags:
    """Hold the EXIF exposure parameters used for Exposure Normalization."""

    exposure_time_seconds: float | None = None
    f_number: float | None = None
    iso_speed: float | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class SourceImageRecord:
    """Describe one Source Image with its capture metadata and oriented dimensions."""

    path: pathlib.Path
    relative_posix_path: str
    capture_local_time: datetime.datetime
    oriented_dimensions: FrameDimensions
    capture_offset: datetime.timedelta | None = None
    exposure_tags: ExifExposureTags = ExifExposureTags()

    def __post_init__(self) -> None:
        if self.capture_local_time.tzinfo is not None:
            raise ValueError(
                "capture_local_time must be a naive camera wall-clock datetime, "
                f"received {self.capture_local_time!r}"
            )

    @property
    def capture_instant_utc(self) -> datetime.datetime | None:
        """Return the capture time as an aware UTC instant when its offset is known."""
        if self.capture_offset is None:
            return None
        local_timezone = datetime.timezone(self.capture_offset)
        aware_local_time = self.capture_local_time.replace(tzinfo=local_timezone)
        return aware_local_time.astimezone(datetime.UTC)


@dataclasses.dataclass(frozen=True, slots=True)
class ScanResult:
    """Hold the valid Source Image records and the skipped invalid file count."""

    records: tuple[SourceImageRecord, ...]
    skipped_invalid_count: int


@dataclasses.dataclass(frozen=True, slots=True)
class TemporalGap:
    """Locate a Temporal Gap before a one-based index in the sorted record sequence."""

    before_index: int
    previous_local_time: datetime.datetime
    next_local_time: datetime.datetime
    skipped_duration: datetime.timedelta


@dataclasses.dataclass(frozen=True, slots=True)
class CadenceAnalysis:
    """Hold the effective Capture Cadence and every detected Temporal Gap."""

    capture_cadence: datetime.timedelta | None
    cadence_is_configured: bool
    temporal_gaps: tuple[TemporalGap, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class DimensionPlan:
    """Hold the resolved output canvas and 0-based `mismatched_indices` into the sorted records."""

    output_dimensions: FrameDimensions
    dominant_aspect_ratio: float
    target_aspect_ratio: float
    mismatched_indices: frozenset[int]


@dataclasses.dataclass(frozen=True, slots=True)
class ExposurePlan:
    """Hold the sequence-wide Reference Exposure and per-frame normalization factors."""

    enabled: bool
    reference_exposure_ev: float | None
    frame_ev_shifts: tuple[float, ...]
    frame_gains: tuple[float, ...]
    missing_exposure_count: int
    clamped_frame_count: int
    assumed_fixed_aperture: bool


@dataclasses.dataclass(frozen=True, slots=True)
class SequencePlan:
    """Hold the complete Pass 1 result that Pass 2 renders from."""

    sorted_records: tuple[SourceImageRecord, ...]
    skipped_invalid_count: int
    cadence_analysis: CadenceAnalysis
    dimension_plan: DimensionPlan
    exposure_plan: ExposurePlan
    slate_frames_per_gap: int
    total_video_frames: int
    playback_duration_seconds: float


@dataclasses.dataclass(frozen=True, slots=True)
class EncodeResult:
    """Hold the emitted frame counts and the destination of a finished encode."""

    emitted_source_frames: int
    emitted_gap_slate_frames: int
    total_emitted_frames: int
    skipped_decode_count: int
    output_path: pathlib.Path


class FrameSinkProtocol(typing.Protocol):
    """Accept raw rgb24 Video Frames for the video encoder."""

    def write_rgb24_frame(self, frame_bytes: bytes) -> None:
        """Write one raw rgb24 Video Frame to the encoder."""
        ...
