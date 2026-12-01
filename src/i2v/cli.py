"""Run the image sequence to video pipeline as the process command-line interface."""

import collections.abc
import logging
import sys

from ._cli_parser import parse_cli_args
from ._encoder import open_ffmpeg_frame_sink, verify_ffmpeg_available
from ._errors import I2vError, require_output_path
from ._models import EncodeResult, RenderConfig, SequencePlan
from ._pass1 import run_pass1
from ._pass2 import run_pass2
from ._progress import CliLoggingSession, ProgressController, configure_cli_logging
from ._summary import format_sequence_summary

# A successful run returns this status whether it printed a dry-run report or
# committed a video file.
SUCCESS_EXIT_CODE = 0

# The report formatter returns no trailing newline, so the CLI owns line termination.
SUMMARY_LINE_TERMINATOR = "\n"

# One INFO line summarizes the finished encode; the frame counts are the numbers a
# user checks against the dry-run report.
ENCODE_SUMMARY_TEMPLATE = (
    "Encoded {total_emitted_frames} Video Frames ({emitted_source_frames} source, "
    "{emitted_gap_slate_frames} gap slate, {skipped_decode_count} skipped) to {output_path}"
)

logger = logging.getLogger(__name__)


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """Run the command-line interface and return its process exit code.

    Args:
        argv: The argument vector to parse, or `None` to read `sys.argv`.

    Returns:
        `0` after a dry-run report or a finished encode, the `I2vError` exit code
        for an expected failure, and `2` for a CLI usage error.
    """
    with configure_cli_logging() as logging_session:
        return _run_invocation(argv, logging_session)


def _run_invocation(
    argv: collections.abc.Sequence[str] | None,
    logging_session: CliLoggingSession,
) -> int:
    """Run one parsed invocation inside the diagnostic boundary of its session."""
    try:
        config = parse_cli_args(argv)
        progress = logging_session.build_progress_controller(
            no_progress=config.execution.no_progress,
        )
        if not config.scan.dry_run:
            # A missing encoder must fail before Pass 1 scans the whole input.
            verify_ffmpeg_available(config.output.encoding.codec)
        plan = run_pass1(config, progress=progress)
        _print_summary(plan, config)
        if config.scan.dry_run:
            return SUCCESS_EXIT_CODE
        encode_result = _encode_plan(plan, config, progress)
        logger.info(_format_encode_summary(encode_result))
        return SUCCESS_EXIT_CODE
    except I2vError as error:
        logger.error(str(error))
        return error.exit_code


def _print_summary(plan: SequencePlan, config: RenderConfig) -> None:
    """Write the Pass 1 report to stdout as one newline-terminated block."""
    summary_text = format_sequence_summary(plan, config)
    sys.stdout.write(f"{summary_text}{SUMMARY_LINE_TERMINATOR}")
    sys.stdout.flush()


def _encode_plan(
    plan: SequencePlan,
    config: RenderConfig,
    progress: ProgressController,
) -> EncodeResult:
    """Stream every planned Video Frame into one encoder process."""
    output_path = require_output_path(config.output.output_path)
    target_dimensions = plan.dimension_plan.output_dimensions
    with open_ffmpeg_frame_sink(
        output_path,
        config.output.encoding,
        target_dimensions,
    ) as frame_sink:
        return run_pass2(plan, config, frame_sink, progress=progress)


def _format_encode_summary(encode_result: EncodeResult) -> str:
    """Render the one-line INFO report of the finished encode."""
    return ENCODE_SUMMARY_TEMPLATE.format(
        total_emitted_frames=encode_result.total_emitted_frames,
        emitted_source_frames=encode_result.emitted_source_frames,
        emitted_gap_slate_frames=encode_result.emitted_gap_slate_frames,
        skipped_decode_count=encode_result.skipped_decode_count,
        output_path=encode_result.output_path,
    )
