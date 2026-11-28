"""Define the expected failures that map to process exit codes."""

import pathlib

# Any failure after argument parsing exits with the conventional generic error
# status; only CLI usage errors get their own code.
GENERIC_FAILURE_EXIT_CODE = 1
# CLI syntax and startup validation failures mirror the conventional ``argparse``
# usage-error status so scripts can tell them apart from pipeline failures.
CLI_USAGE_EXIT_CODE = 2


class I2vError(Exception):
    """Base class for every expected failure carrying a process exit code."""

    exit_code: int = GENERIC_FAILURE_EXIT_CODE


class CliValidationError(I2vError):
    """Report invalid command-line syntax or failed startup argument validation."""

    exit_code = CLI_USAGE_EXIT_CODE


class InvalidImageError(I2vError):
    """Report a Source Image file that cannot be read, decoded, or timestamped."""

    exit_code = GENERIC_FAILURE_EXIT_CODE

    def __init__(self, offending_path: pathlib.Path, reason: str) -> None:
        """Store the offending path and fold it into the diagnostic message."""
        super().__init__(f"{reason}: {offending_path}")
        self.offending_path = offending_path


class InsufficientSequenceError(I2vError):
    """Report fewer than two valid Source Images remaining to encode."""

    exit_code = GENERIC_FAILURE_EXIT_CODE


class CadenceInferenceError(I2vError):
    """Report an inferred Capture Cadence that cannot measure Temporal Gaps."""

    exit_code = GENERIC_FAILURE_EXIT_CODE


class AspectMismatchError(I2vError):
    """Report Source Images deviating from the target aspect ratio under `fail`."""

    exit_code = GENERIC_FAILURE_EXIT_CODE


class EncodingError(I2vError):
    """Report a missing encoder executable, broken pipe, or failed encode run."""

    exit_code = GENERIC_FAILURE_EXIT_CODE
