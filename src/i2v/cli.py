"""Run the image sequence to video pipeline as the process command-line interface."""

import collections.abc
import logging
import pathlib
import sys
import typing

from ._cli_parser import parse_cli_args
from ._encoder import open_ffmpeg_frame_sink, verify_ffmpeg_available
from ._errors import CliValidationError, I2vError
from ._models import EncodeResult, RenderConfig, SequencePlan
from ._pass1 import run_pass1
from ._pass2 import run_pass2
from ._summary import format_sequence_summary

# A successful run returns this status whether it printed a dry-run report or
# committed a video file.
SUCCESS_EXIT_CODE = 0

# Diagnostics go to stderr so the dry-run report stays the only stdout payload a
# caller can pipe.
LOG_LEVEL = logging.INFO
# The level word plus the message is enough context for a CLI; timestamps and file
# paths would bury the diagnostic.
LOG_FORMAT = "%(levelname)s: %(message)s"
# The CLI configures the package logger rather than the root logger, so a caller's
# own logging setup survives an invoked `main`.
PACKAGE_LOGGER_NAME = "i2v"

# The report formatter returns no trailing newline, so the CLI owns line termination.
SUMMARY_LINE_TERMINATOR = "\n"

# One INFO line summarizes the finished encode; the frame counts are the numbers a
# user checks against the dry-run report.
ENCODE_SUMMARY_TEMPLATE = (
    "Encoded {total_emitted_frames} Video Frames ({emitted_source_frames} source, "
    "{emitted_gap_slate_frames} gap slate, {skipped_decode_count} skipped) to {output_path}"
)

# The parser requires `--output` outside `--dry-run`, so this guard only keeps the
# sink call's path argument honest for hand-built configurations.
MISSING_OUTPUT_PATH_MESSAGE = (
    "encoding requires an output path, but the render configuration declares none"
)

logger = logging.getLogger(__name__)


class _StderrLogHandler(logging.StreamHandler[typing.TextIO]):
    """Mark the CLI's own stderr handler so a repeated invocation replaces it."""


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """Run the command-line interface and return its process exit code.

    Args:
        argv: The argument vector to parse, or `None` to read `sys.argv`.

    Returns:
        `0` after a dry-run report or a finished encode, the `I2vError` exit code
        for an expected failure, and `2` for a CLI usage error.
    """
    _configure_logging()
    try:
        config = parse_cli_args(argv)
        if not config.scan.dry_run:
            verify_ffmpeg_available()
        plan = run_pass1(config)
        _print_summary(plan, config)
        if config.scan.dry_run:
            return SUCCESS_EXIT_CODE
        encode_result = _encode_plan(plan, config)
        logger.info(_format_encode_summary(encode_result))
        return SUCCESS_EXIT_CODE
    except I2vError as error:
        logger.error(str(error))
        return error.exit_code


def _configure_logging() -> None:
    """Install one INFO handler on stderr for the package logger of this invocation."""
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    package_logger.setLevel(LOG_LEVEL)
    for existing_handler in list(package_logger.handlers):
        if isinstance(existing_handler, _StderrLogHandler):
            package_logger.removeHandler(existing_handler)
    handler = _StderrLogHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    package_logger.addHandler(handler)
    # The handler above owns stderr for the duration of one invocation; propagating
    # into a root logger would print every line twice in an embedding caller.
    package_logger.propagate = False


def _print_summary(plan: SequencePlan, config: RenderConfig) -> None:
    """Write the Pass 1 report to stdout as one newline-terminated block."""
    summary_text = format_sequence_summary(plan, config)
    sys.stdout.write(f"{summary_text}{SUMMARY_LINE_TERMINATOR}")
    sys.stdout.flush()


def _encode_plan(plan: SequencePlan, config: RenderConfig) -> EncodeResult:
    """Stream every planned Video Frame into one encoder process."""
    output_path = _require_output_path(config)
    target_dimensions = plan.dimension_plan.output_dimensions
    with open_ffmpeg_frame_sink(
        output_path,
        config.output.encoding,
        target_dimensions,
    ) as frame_sink:
        return run_pass2(plan, config, frame_sink)


def _require_output_path(config: RenderConfig) -> pathlib.Path:
    """Return the configured destination video path or reject an encode without one."""
    # `run_pass2` has its own equivalent check, but it runs only after the sink is
    # open, and the sink needs this non-optional path first; the parser's
    # `--output` rule makes this branch unreachable through `main`.
    output_path = config.output.output_path
    if output_path is None:
        raise CliValidationError(MISSING_OUTPUT_PATH_MESSAGE)
    return output_path


def _format_encode_summary(encode_result: EncodeResult) -> str:
    """Render the one-line INFO report of the finished encode."""
    return ENCODE_SUMMARY_TEMPLATE.format(
        total_emitted_frames=encode_result.total_emitted_frames,
        emitted_source_frames=encode_result.emitted_source_frames,
        emitted_gap_slate_frames=encode_result.emitted_gap_slate_frames,
        skipped_decode_count=encode_result.skipped_decode_count,
        output_path=encode_result.output_path,
    )
