"""Define the frozen domain models shared across the Pass 1 and Pass 2 stages."""

import dataclasses
import datetime
import enum
import fractions
import math
import os
import pathlib
import typing

# yuv420p stores chroma on a 2x2 grid, so every output dimension must be an even
# number of pixels and the smallest encodable canvas is 2x2 pixels.
MIN_EXPLICIT_DIMENSION_PIXELS = 2
EVEN_PIXEL_ALIGNMENT = 2

# Wall-clock durations split into standard whole-second units, shared so every
# module divides a day into identical arithmetic units.
SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400

# Aspect-ratio agreement tolerates a 0.5% relative difference to absorb camera
# even-pixel rounding. The exact rational twin keeps Pass 1 grouping and Pass 2
# conforming on the same boundary instead of trusting binary float division.
ASPECT_RATIO_TOLERANCE = 0.005
ASPECT_RATIO_TOLERANCE_FRACTION = fractions.Fraction(5, 1000)
ASPECT_RATIO_TOLERANCE_NUMERATOR = ASPECT_RATIO_TOLERANCE_FRACTION.numerator
ASPECT_RATIO_TOLERANCE_DENOMINATOR = ASPECT_RATIO_TOLERANCE_FRACTION.denominator
# A float ratio expands into an arbitrarily long binary fraction, so recover the
# camera ratio it denotes with the largest denominator a real ratio can need.
MAX_EXACT_RATIO_DENOMINATOR = 10_000_000

# Rendering saturates memory bandwidth long before eight threads, so the pool is
# capped there and never falls below one (a single worker renders serially).
MAX_DEFAULT_WORKERS = 8
MINIMUM_WORKERS = 1

# One sRGB colour channel is an unsigned 8-bit value.
MINIMUM_COLOUR_CHANNEL_VALUE = 0
MAXIMUM_COLOUR_CHANNEL_VALUE = 255
COLOUR_CHANNEL_COUNT = 3

# A recurring weekly Capture Window addresses minutes of the day and weekday
# indices that follow `datetime.date.weekday()` (Monday is 0, Sunday is 6).
MINUTES_PER_DAY = SECONDS_PER_DAY // SECONDS_PER_MINUTE
WEEKDAY_INDEX_COUNT = 7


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


class PadMode(enum.StrEnum):
    """Select the backdrop fill style applied when padding a non-filling frame."""

    BLUR = "blur"
    COLOR = "color"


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


def are_dimensions_within_aspect_tolerance(
    first: FrameDimensions,
    second: FrameDimensions,
) -> bool:
    """Return whether two frames' aspect ratios agree within the relative tolerance."""
    first_cross_product = first.width * second.height
    second_cross_product = second.width * first.height
    deviation = abs(first_cross_product - second_cross_product)
    # Integer cross-multiplication keeps the boundary exact in both argument
    # orders, which dividing two floats cannot guarantee at the tolerance edge.
    allowed_deviation = ASPECT_RATIO_TOLERANCE_NUMERATOR * min(
        first_cross_product,
        second_cross_product,
    )
    return deviation * ASPECT_RATIO_TOLERANCE_DENOMINATOR <= allowed_deviation


def is_dimensions_within_ratio_tolerance(
    dimensions: FrameDimensions,
    reference_ratio: float,
) -> bool:
    """Return whether a frame's aspect ratio matches a reference ratio within the tolerance.

    Args:
        dimensions: The frame whose aspect ratio is compared.
        reference_ratio: The width-to-height ratio to compare against.

    Returns:
        Whether both ratios agree within the relative tolerance.

    Raises:
        ValueError: If `reference_ratio` is not a finite positive number.
    """
    if not math.isfinite(reference_ratio) or reference_ratio <= 0.0:
        raise ValueError(
            f"reference aspect ratio must be a finite positive number, received {reference_ratio}"
        )
    # The observed ratio is built from the integer edges so it stays exact; only
    # the float reference needs its denominator bounded.
    observed_ratio = fractions.Fraction(dimensions.width, dimensions.height)
    reference_fraction = fractions.Fraction(reference_ratio).limit_denominator(
        MAX_EXACT_RATIO_DENOMINATOR
    )
    deviation = abs(observed_ratio - reference_fraction)
    allowed_deviation = ASPECT_RATIO_TOLERANCE_FRACTION * min(observed_ratio, reference_fraction)
    return deviation <= allowed_deviation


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
class PadConfig:
    """Configure the backdrop fill style and the sRGB fill colour it pads with."""

    mode: PadMode = PadMode.BLUR
    color_rgb: tuple[int, int, int] = (0, 0, 0)

    def __post_init__(self) -> None:
        if len(self.color_rgb) != COLOUR_CHANNEL_COUNT:
            raise ValueError(
                f"pad color needs {COLOUR_CHANNEL_COUNT} sRGB channels, "
                f"received {len(self.color_rgb)}"
            )
        if not all(
            MINIMUM_COLOUR_CHANNEL_VALUE <= channel_value <= MAXIMUM_COLOUR_CHANNEL_VALUE
            for channel_value in self.color_rgb
        ):
            raise ValueError(
                "pad color channels must be 8-bit sRGB values in "
                f"{MINIMUM_COLOUR_CHANNEL_VALUE}..{MAXIMUM_COLOUR_CHANNEL_VALUE}, "
                f"received {self.color_rgb}"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class OutputConfig:
    """Configure the output destination, resolution, aspect handling, and backdrop."""

    output_path: pathlib.Path | None = None
    overwrite: bool = False
    resolution_spec: ResolutionSpec = ResolutionSpec(preset=ResolutionPreset.P720)
    aspect_mismatch: AspectMismatchPolicy = AspectMismatchPolicy.PAD
    encoding: EncodingConfig = EncodingConfig()
    padding: PadConfig = PadConfig()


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
class CaptureWindowRule:
    """Describe one parsed recurring local Capture Window inclusion or exclusion rule."""

    raw_expression: str
    canonical_expression: str
    weekdays: frozenset[int]
    start_minute: int
    end_minute: int

    def __post_init__(self) -> None:
        if any(not 0 <= weekday < WEEKDAY_INDEX_COUNT for weekday in self.weekdays):
            raise ValueError(
                f"weekdays must lie in 0..{WEEKDAY_INDEX_COUNT - 1} (Mon..Sun), "
                f"received {sorted(self.weekdays)}"
            )
        if not 0 <= self.start_minute < MINUTES_PER_DAY:
            raise ValueError(
                f"start_minute must lie in 0..{MINUTES_PER_DAY - 1}, received {self.start_minute}"
            )
        if not 0 <= self.end_minute <= MINUTES_PER_DAY:
            raise ValueError(
                f"end_minute must lie in 0..{MINUTES_PER_DAY}, received {self.end_minute}"
            )
        if self.start_minute == self.end_minute:
            raise ValueError(
                f"start_minute and end_minute must differ, both are {self.start_minute}"
            )


@dataclasses.dataclass(frozen=True, slots=True)
class WindowConfig:
    """Configure the recurring Capture Window inclusion and exclusion rules."""

    take_rules: tuple[CaptureWindowRule, ...] = ()
    skip_rules: tuple[CaptureWindowRule, ...] = ()

    @property
    def is_configured(self) -> bool:
        """Return whether at least one Capture Window rule is configured."""
        return bool(self.take_rules or self.skip_rules)


def resolve_default_workers(cpu_count: int | None = None) -> int:
    """Return the default Pass-2 worker count capped by the detected CPU count."""
    detected_cpu_count = os.cpu_count() if cpu_count is None else cpu_count
    if detected_cpu_count is None or detected_cpu_count < MINIMUM_WORKERS:
        return MINIMUM_WORKERS
    return min(MAX_DEFAULT_WORKERS, detected_cpu_count)


@dataclasses.dataclass(frozen=True, slots=True)
class ExecutionConfig:
    """Configure the Pass-2 worker pool and progress reporting."""

    workers: int = dataclasses.field(default_factory=resolve_default_workers)
    no_progress: bool = False

    def __post_init__(self) -> None:
        if self.workers < MINIMUM_WORKERS:
            raise ValueError(f"workers must be at least {MINIMUM_WORKERS}, received {self.workers}")


@dataclasses.dataclass(frozen=True, slots=True)
class RenderConfig:
    """Bundle every configuration sub-holder for one render run."""

    scan: ScanConfig
    output: OutputConfig = OutputConfig()
    gaps: GapConfig = GapConfig()
    exposure: ExposureConfig = ExposureConfig()
    overlays: OverlayConfig = OverlayConfig()
    windows: WindowConfig = WindowConfig()
    execution: ExecutionConfig = dataclasses.field(default_factory=ExecutionConfig)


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
    filtered_window_count: int = 0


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
