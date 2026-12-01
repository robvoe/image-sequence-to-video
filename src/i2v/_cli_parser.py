"""Parse command-line arguments into a validated `RenderConfig`."""

import argparse
import collections.abc
import datetime
import math
import pathlib
import re
import typing

from ._errors import CliValidationError
from ._models import (
    MINIMUM_WORKERS,
    AspectMismatchPolicy,
    CaptureWindowRule,
    EncodingConfig,
    ExecutionConfig,
    ExposureConfig,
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
    VideoCodec,
    WindowConfig,
)
from ._windows import parse_capture_window_rule

PROGRAM_NAME = "i2v"

# A Capture Cadence override must describe a positive elapsed interval; zero and
# negative durations cannot measure the time between two Source Images.
MINIMUM_CADENCE_SECONDS = 0.0
# A cadence that rounds to less than one microsecond is indistinguishable from
# zero after `datetime.timedelta` conversion and cannot drive gap detection.
MINIMUM_CADENCE = datetime.timedelta(microseconds=1)
# The documented duration suffixes map to their length in seconds.
DURATION_UNIT_SUFFIX_SECONDS: dict[str, float] = {
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
}
# Accept only `<digits>[.<digits>]` plus an optional `s`, `m`, or `h` unit;
# example match: "1.5m" -> magnitude "1.5", unit "m".
CADENCE_DURATION_PATTERN = re.compile(r"^(?P<magnitude>[0-9]+(?:\.[0-9]+)?)(?P<unit>[smh])?$")
# Accept only `<digits>x<digits>` for an explicit resolution;
# example match: "1920x1080" -> width "1920", height "1080".
EXPLICIT_RESOLUTION_PATTERN = re.compile(r"^(?P<width>[0-9]+)x(?P<height>[0-9]+)$")

# A gap threshold must strictly exceed the cadence; at exactly 1.0 every normal
# cadence interval would be classified as a Temporal Gap.
MINIMUM_GAP_MULTIPLIER = 1.0
# A zero-length Gap Slate would emit no frames, so its duration must be positive.
MINIMUM_GAP_SLATE_SECONDS = 0.0
# An EV clamp of zero is valid: it disables any brightness correction.
MINIMUM_MAX_EV_SHIFT = 0.0
# Playback frame rate must be positive; zero would freeze or divide by zero.
MINIMUM_FPS = 0.0
# CRF is bounded by the encoders' documented 0-51 range.
MINIMUM_CRF = 0
MAXIMUM_CRF = 51
# Codec-specific CRF defaults keep quality consistent across encoders.
DEFAULT_CRF_H264 = 23
DEFAULT_CRF_H265 = 28
# Overlay scale multipliers must be positive to render a visible overlay.
MINIMUM_OVERLAY_SCALE = 0.0
# A pad colour is a complete 6-digit sRGB hex triplet, so both anchors are required
# and the hex digits are accepted in either case.
PAD_COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")
# The pattern consumes the leading marker, so only the six digits reach `bytes.fromhex`.
PAD_COLOR_PREFIX = "#"
# A blurred pad samples the frame itself, so the fill colour stays the model's neutral
# default; deriving it keeps the parser from drifting away from `PadConfig`.
DEFAULT_PAD_COLOR_RGB: tuple[int, int, int] = PadConfig().color_rgb


class _CliArgumentParser(argparse.ArgumentParser):
    """Report usage errors as `CliValidationError` instead of exiting the process."""

    def error(self, message: str) -> typing.NoReturn:
        """Raise a CLI validation error carrying the argparse diagnostic."""
        raise CliValidationError(message)


def parse_cadence_duration(raw_duration: str) -> datetime.timedelta:
    """Parse a positive seconds value with an optional `s`, `m`, or `h` suffix."""
    match = CADENCE_DURATION_PATTERN.fullmatch(raw_duration)
    if match is None:
        raise CliValidationError(_cadence_error_message(raw_duration))
    magnitude = float(match.group("magnitude"))
    if not math.isfinite(magnitude) or magnitude <= MINIMUM_CADENCE_SECONDS:
        raise CliValidationError(_cadence_error_message(raw_duration))
    unit = match.group("unit")
    multiplier = 1.0 if unit is None else DURATION_UNIT_SUFFIX_SECONDS[unit]
    try:
        duration = datetime.timedelta(seconds=magnitude * multiplier)
    except OverflowError as error:
        raise CliValidationError(_cadence_error_message(raw_duration)) from error
    if duration < MINIMUM_CADENCE:
        raise CliValidationError(
            f"--cadence must be at least one microsecond, received {raw_duration!r}"
        )
    return duration


def parse_resolution_spec(raw_resolution: str) -> ResolutionSpec:
    """Parse a named resolution preset or explicit even `<width>x<height>` dimensions."""
    try:
        preset = ResolutionPreset(raw_resolution)
    except ValueError:
        # A non-preset value must be an explicit WIDTHxHEIGHT specification.
        return _parse_explicit_resolution(raw_resolution)
    return ResolutionSpec(preset=preset)


def parse_cli_args(argv: collections.abc.Sequence[str] | None = None) -> RenderConfig:
    """Parse command-line arguments and validate every flag and startup rule."""
    parser = _build_argument_parser()
    parsed = parser.parse_args(argv)

    gap_multiplier = _read_finite_float("--gap-multiplier", parsed.gap_multiplier)
    _require_greater_than("--gap-multiplier", gap_multiplier, MINIMUM_GAP_MULTIPLIER)
    gap_slate_seconds = _read_finite_float("--gap-slate-seconds", parsed.gap_slate_seconds)
    _require_greater_than("--gap-slate-seconds", gap_slate_seconds, MINIMUM_GAP_SLATE_SECONDS)
    max_ev_shift = _read_finite_float("--max-ev-shift", parsed.max_ev_shift)
    _require_at_least("--max-ev-shift", max_ev_shift, MINIMUM_MAX_EV_SHIFT)
    fps = _read_finite_float("--fps", parsed.fps)
    _require_greater_than("--fps", fps, MINIMUM_FPS)
    timestamp_scale = _read_finite_float("--timestamp-scale", parsed.timestamp_scale)
    _require_greater_than("--timestamp-scale", timestamp_scale, MINIMUM_OVERLAY_SCALE)
    dial_scale = _read_finite_float("--dial-scale", parsed.dial_scale)
    _require_greater_than("--dial-scale", dial_scale, MINIMUM_OVERLAY_SCALE)

    configured_cadence: datetime.timedelta | None = None
    if parsed.cadence is not None:
        configured_cadence = parse_cadence_duration(parsed.cadence)

    codec = VideoCodec(parsed.codec)
    crf = _resolve_crf(codec, parsed.crf)
    resolution_spec = parse_resolution_spec(parsed.resolution)

    _validate_input_dir_argument(parsed.input_dir)
    input_dir = pathlib.Path(parsed.input_dir)
    _validate_input_dir(input_dir)
    dry_run = bool(parsed.dry_run)
    overwrite = bool(parsed.overwrite)
    output_path = _resolve_output_path(parsed.output, overwrite=overwrite, dry_run=dry_run)

    scan_config = ScanConfig(
        input_dir=input_dir,
        recursive=not bool(parsed.no_recursive),
        skip_invalid=bool(parsed.skip_invalid),
        dry_run=dry_run,
    )
    encoding_config = EncodingConfig(fps=fps, codec=codec, crf=crf)
    output_config = OutputConfig(
        output_path=output_path,
        overwrite=overwrite,
        resolution_spec=resolution_spec,
        aspect_mismatch=AspectMismatchPolicy(parsed.aspect_mismatch),
        encoding=encoding_config,
        padding=_resolve_pad_config(parsed.pad_mode, parsed.pad_color),
    )
    gap_config = GapConfig(
        configured_cadence=configured_cadence,
        gap_multiplier=gap_multiplier,
        gap_mode=GapMode(parsed.gap_mode),
        gap_slate_seconds=gap_slate_seconds,
    )
    exposure_config = ExposureConfig(
        normalize_exposure=bool(parsed.normalize_exposure),
        max_ev_shift=max_ev_shift,
    )
    overlay_config = OverlayConfig(
        language=Language(parsed.lang),
        timestamp=OverlayPlacement(
            enabled=not bool(parsed.no_timestamp),
            position=OverlayCorner(parsed.timestamp_position),
            scale=timestamp_scale,
        ),
        day_dial=OverlayPlacement(
            enabled=not bool(parsed.no_day_dial),
            position=OverlayCorner(parsed.dial_position),
            scale=dial_scale,
        ),
    )
    return RenderConfig(
        scan=scan_config,
        output=output_config,
        gaps=gap_config,
        exposure=exposure_config,
        overlays=overlay_config,
        windows=_resolve_window_config(parsed.take_window, parsed.skip_window),
        execution=_resolve_execution_config(
            parsed.workers,
            no_progress=bool(parsed.no_progress),
        ),
    )


def _build_argument_parser() -> argparse.ArgumentParser:
    """Build the `i2v` argument parser with every documented flag and default."""
    parser = _CliArgumentParser(
        prog=PROGRAM_NAME,
        description="Compile a chronological image sequence into a time-lapse video.",
    )
    parser.add_argument(
        "input_dir",
        metavar="<input_dir>",
        help="Root directory scanned for Source Images.",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="<path>",
        default=None,
        help="Destination .mp4 video path (required unless --dry-run).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Permit overwriting an existing --output file.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Scan only the top level of <input_dir>.",
    )
    parser.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Warn and skip unreadable or untimestamped image files.",
    )
    parser.add_argument(
        "--take-window",
        metavar="<expr>",
        action="append",
        default=None,
        help="Recurring local Capture Window inclusion rule; may be repeated.",
    )
    parser.add_argument(
        "--skip-window",
        metavar="<expr>",
        action="append",
        default=None,
        help="Recurring local Capture Window exclusion rule; may be repeated.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run Pass 1 only and print the sequence summary.",
    )
    parser.add_argument(
        "--cadence",
        metavar="<duration>",
        default=None,
        help="Override Capture Cadence in seconds or with an s, m, or h suffix.",
    )
    parser.add_argument(
        "--gap-multiplier",
        metavar="<float>",
        type=float,
        default=1.5,
        help="Threshold multiplier above which a Temporal Gap is detected.",
    )
    parser.add_argument(
        "--gap-mode",
        choices=tuple(member.value for member in GapMode),
        default=GapMode.SLATE.value,
        help="Insert Gap Slate frames at each Temporal Gap or stitch directly across.",
    )
    parser.add_argument(
        "--gap-slate-seconds",
        metavar="<float>",
        type=float,
        default=2.0,
        help="Playback duration of each inserted Gap Slate in seconds.",
    )
    parser.add_argument(
        "--normalize-exposure",
        action="store_true",
        help="Enable EXIF linear-light EV Exposure Normalization.",
    )
    parser.add_argument(
        "--max-ev-shift",
        metavar="<float>",
        type=float,
        default=4.0,
        help="Symmetric clamp ceiling in EV stops for Exposure Normalization.",
    )
    parser.add_argument(
        "--aspect-mismatch",
        choices=tuple(member.value for member in AspectMismatchPolicy),
        default=AspectMismatchPolicy.PAD.value,
        help="Policy for Source Images whose aspect ratio differs from the canvas.",
    )
    parser.add_argument(
        "--pad-mode",
        choices=tuple(member.value for member in PadMode),
        default=None,
        help="Backdrop fill style used by the pad policy.",
    )
    parser.add_argument(
        "--pad-color",
        metavar="<#RRGGBB>",
        default=None,
        help="Solid sRGB fill color for the pad policy; implies --pad-mode color.",
    )
    parser.add_argument(
        "--resolution",
        metavar="<preset|WxH>",
        default=ResolutionPreset.P720.value,
        help="Output sizing preset or explicit even width x height.",
    )
    parser.add_argument(
        "--fps",
        metavar="<number>",
        type=float,
        default=10.0,
        help="Output playback frame rate.",
    )
    parser.add_argument(
        "--codec",
        choices=tuple(member.value for member in VideoCodec),
        default=VideoCodec.H264.value,
        help="Video compression codec inside the .mp4 container.",
    )
    parser.add_argument(
        "--crf",
        metavar="<int>",
        type=int,
        default=None,
        help="Constant Rate Factor override passed to the video encoder.",
    )
    parser.add_argument(
        "--lang",
        choices=tuple(member.value for member in Language),
        default=Language.EN.value,
        help="Localization language for overlays and Gap Slates.",
    )
    parser.add_argument(
        "--no-timestamp",
        action="store_true",
        help="Disable the Timestamp Overlay.",
    )
    parser.add_argument(
        "--no-day-dial",
        action="store_true",
        help="Disable the Day-Progress Dial.",
    )
    parser.add_argument(
        "--timestamp-position",
        choices=tuple(member.value for member in OverlayCorner),
        default=OverlayCorner.BOTTOM_LEFT.value,
        help="Corner placement for the Timestamp Overlay.",
    )
    parser.add_argument(
        "--dial-position",
        choices=tuple(member.value for member in OverlayCorner),
        default=OverlayCorner.BOTTOM_RIGHT.value,
        help="Corner placement for the Day-Progress Dial.",
    )
    parser.add_argument(
        "--timestamp-scale",
        metavar="<float>",
        type=float,
        default=1.0,
        help="Relative size multiplier for the Timestamp Overlay.",
    )
    parser.add_argument(
        "--dial-scale",
        metavar="<float>",
        type=float,
        default=1.0,
        help="Relative size multiplier for the Day-Progress Dial.",
    )
    parser.add_argument(
        "--workers",
        metavar="<int>",
        type=int,
        default=None,
        help="Pass-2 worker thread count; defaults to min(8, cpu_count).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Suppress the per-pass progress bars on stderr.",
    )
    return parser


def _cadence_error_message(raw_duration: str) -> str:
    """Build the shared diagnostic for an unusable cadence duration."""
    return (
        "--cadence expects a positive number with an optional s, m, or h "
        f"suffix, received {raw_duration!r}"
    )


def _parse_explicit_resolution(raw_resolution: str) -> ResolutionSpec:
    """Parse `<width>x<height>` into a validated explicit resolution spec."""
    match = EXPLICIT_RESOLUTION_PATTERN.fullmatch(raw_resolution)
    if match is None:
        raise CliValidationError(_resolution_error_message(raw_resolution))
    try:
        width = int(match.group("width"))
        height = int(match.group("height"))
    except ValueError as error:
        raise CliValidationError(_resolution_error_message(raw_resolution)) from error
    try:
        dimensions = FrameDimensions(width=width, height=height)
        return ResolutionSpec(explicit_dimensions=dimensions)
    except ValueError as error:
        raise CliValidationError(f"{_resolution_error_message(raw_resolution)}: {error}") from error


def _resolution_error_message(raw_resolution: str) -> str:
    """Build the shared diagnostic for an unusable resolution spec."""
    return (
        "--resolution expects a preset or explicit <width>x<height> with even "
        f"dimensions, received {raw_resolution!r}"
    )


def _read_finite_float(flag_name: str, value: float) -> float:
    """Return a finite floating-point flag value or raise `CliValidationError`."""
    if not math.isfinite(value):
        raise CliValidationError(f"{flag_name} must be a finite number, received {value}")
    return value


def _require_greater_than(flag_name: str, value: float, threshold: float) -> None:
    """Raise `CliValidationError` when a value does not exceed its threshold."""
    if value <= threshold:
        raise CliValidationError(f"{flag_name} must be greater than {threshold}, received {value}")


def _require_at_least(flag_name: str, value: float, threshold: float) -> None:
    """Raise `CliValidationError` when a value falls below its inclusive minimum."""
    if value < threshold:
        raise CliValidationError(f"{flag_name} must be at least {threshold}, received {value}")


def _resolve_crf(codec: VideoCodec, raw_crf: int | None) -> int:
    """Resolve the explicit CRF or the codec-specific default within the valid range."""
    if raw_crf is None:
        return DEFAULT_CRF_H265 if codec is VideoCodec.H265 else DEFAULT_CRF_H264
    if raw_crf < MINIMUM_CRF or raw_crf > MAXIMUM_CRF:
        raise CliValidationError(
            f"--crf must be between {MINIMUM_CRF} and {MAXIMUM_CRF}, received {raw_crf}"
        )
    return raw_crf


def _resolve_pad_config(raw_pad_mode: str | None, raw_pad_color: str | None) -> PadConfig:
    """Resolve the backdrop fill style and its sRGB fill colour."""
    color_rgb = DEFAULT_PAD_COLOR_RGB if raw_pad_color is None else _parse_pad_color(raw_pad_color)
    if raw_pad_mode is None:
        # A colour without an explicit mode selects solid bars; no colour keeps blur.
        implied_mode = PadMode.BLUR if raw_pad_color is None else PadMode.COLOR
        return PadConfig(mode=implied_mode, color_rgb=color_rgb)
    mode = PadMode(raw_pad_mode)
    if mode is PadMode.BLUR and raw_pad_color is not None:
        raise CliValidationError(
            f"--pad-color must not be combined with an explicit --pad-mode {PadMode.BLUR.value}"
        )
    return PadConfig(mode=mode, color_rgb=color_rgb)


def _parse_pad_color(raw_pad_color: str) -> tuple[int, int, int]:
    """Parse a `#RRGGBB` fill colour into its three 8-bit sRGB channels."""
    if PAD_COLOR_PATTERN.fullmatch(raw_pad_color) is None:
        raise CliValidationError(
            f"--pad-color expects a 6-digit #RRGGBB hex colour, received {raw_pad_color!r}"
        )
    # The pattern already rejected every non-hex or short value, and it does so
    # first because `bytes.fromhex` silently ignores whitespace inside its input.
    channel_bytes = bytes.fromhex(raw_pad_color.removeprefix(PAD_COLOR_PREFIX))
    return (channel_bytes[0], channel_bytes[1], channel_bytes[2])


def _resolve_window_config(
    raw_take_expressions: collections.abc.Sequence[str] | None,
    raw_skip_expressions: collections.abc.Sequence[str] | None,
) -> WindowConfig:
    """Build the Capture Window rules from the repeated take and skip flags."""
    return WindowConfig(
        take_rules=_parse_window_rules(raw_take_expressions),
        skip_rules=_parse_window_rules(raw_skip_expressions),
    )


def _parse_window_rules(
    raw_expressions: collections.abc.Sequence[str] | None,
) -> tuple[CaptureWindowRule, ...]:
    """Parse repeated Capture Window expressions, preserving the given order."""
    if raw_expressions is None:
        return ()
    return tuple(parse_capture_window_rule(expression) for expression in raw_expressions)


def _resolve_execution_config(raw_workers: int | None, *, no_progress: bool) -> ExecutionConfig:
    """Resolve the Pass-2 worker count and progress reporting flag."""
    if raw_workers is None:
        # The model's default worker count is capped by the CPU count and can never
        # fall below the CLI floor, so only a user-supplied value needs checking.
        return ExecutionConfig(no_progress=no_progress)
    _require_at_least("--workers", raw_workers, MINIMUM_WORKERS)
    return ExecutionConfig(workers=raw_workers, no_progress=no_progress)


def _validate_input_dir_argument(raw_input_dir: str) -> None:
    """Reject an empty or whitespace-only `<input_dir>` before path normalization."""
    if not raw_input_dir.strip():
        raise CliValidationError("<input_dir> must not be empty")


def _validate_input_dir(input_dir: pathlib.Path) -> None:
    """Raise `CliValidationError` unless the input path exists and is a directory."""
    if not input_dir.exists():
        raise CliValidationError(f"input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise CliValidationError(f"input path must be a directory: {input_dir}")


def _resolve_output_path(
    raw_output: str | None,
    *,
    overwrite: bool,
    dry_run: bool,
) -> pathlib.Path | None:
    """Validate the destination rules and return the output path, or `None` in dry-run."""
    if raw_output is None:
        if not dry_run:
            raise CliValidationError("--output is required unless --dry-run is given")
        return None
    # An empty destination names no usable file in any mode, so a dry run rejects it too.
    if not raw_output.strip():
        raise CliValidationError("--output must not be empty")
    output_path = pathlib.Path(raw_output)
    if dry_run:
        return output_path
    if output_path.is_dir():
        raise CliValidationError(f"--output must not be an existing directory: {output_path}")
    parent_dir = output_path.parent
    if not parent_dir.exists():
        raise CliValidationError(f"--output parent directory does not exist: {parent_dir}")
    if not parent_dir.is_dir():
        raise CliValidationError(f"--output parent path is not a directory: {parent_dir}")
    # A dangling symlink occupies the destination even though no file resolves, so
    # replacing it still requires --overwrite.
    if (output_path.exists() or output_path.is_symlink()) and not overwrite:
        raise CliValidationError(
            f"--output already exists; pass --overwrite to replace it: {output_path}"
        )
    return output_path
