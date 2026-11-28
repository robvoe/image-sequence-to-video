"""Command-line entry point for the image sequence to video compiler."""

import collections.abc

# Process exit code for a successful run, shared by every CLI entry path.
SUCCESS_EXIT_CODE = 0


def main(argv: collections.abc.Sequence[str] | None = None) -> int:
    """Run the command-line interface and return its process exit code."""
    return SUCCESS_EXIT_CODE
