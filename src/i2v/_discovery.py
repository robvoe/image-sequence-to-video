"""Discover candidate Source Image files and read their capture metadata."""

import collections.abc
import logging
import pathlib

from ._errors import InvalidImageError
from ._exif import read_source_image_record
from ._models import DiscoveredFile, ScanResult, SourceImageRecord
from ._warnings import CategoryWarningAggregator

logger = logging.getLogger(__name__)

# Raster formats accepted as Source Images; matching is case-insensitive because
# cameras write uppercase rollover names such as `IMG_0001.JPG`.
IMAGE_FILE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".png"})

# `**/*` descends into every subdirectory, `*` stays on the top level only.
RECURSIVE_GLOB_PATTERN = "**/*"
TOP_LEVEL_GLOB_PATTERN = "*"

# One WARNING per skip reason keeps console volume constant however many Source
# Images a sequence holds; the per-file evidence is logged at DEBUG instead.
SKIPPED_INVALID_SUMMARY_TEMPLATE = "Skipped invalid Source Images: {count} ({reason})"


def discover_candidate_files(
    input_dir: pathlib.Path,
    *,
    recursive: bool = True,
) -> list[DiscoveredFile]:
    """List candidate Source Image files ordered by their relative POSIX path.

    Args:
        input_dir: Existing input directory; the CLI validates it before discovery.
        recursive: Descend into subdirectories when `True`.

    Returns:
        Matching files ordered by `relative_posix_path` ascending, so Pass 1 never
        depends on filesystem enumeration order.
    """
    glob_pattern = RECURSIVE_GLOB_PATTERN if recursive else TOP_LEVEL_GLOB_PATTERN
    candidates: list[DiscoveredFile] = []
    for path in input_dir.glob(glob_pattern):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_FILE_EXTENSIONS:
            continue
        relative_posix_path = path.relative_to(input_dir).as_posix()
        candidates.append(DiscoveredFile(path=path, relative_posix_path=relative_posix_path))
    candidates.sort(key=lambda candidate: candidate.relative_posix_path)
    return candidates


def scan_source_images(
    candidates: collections.abc.Sequence[DiscoveredFile],
    *,
    skip_invalid: bool = False,
    on_candidate_scanned: collections.abc.Callable[[], None] | None = None,
) -> ScanResult:
    """Read every candidate's capture metadata in the given order.

    Args:
        candidates: Discovered files, normally in relative POSIX path order.
        skip_invalid: Warn and skip invalid files instead of failing fast.
        on_candidate_scanned: Progress hook invoked once per completed candidate,
            so a fail-fast abort leaves it at the candidates read before the failure.

    Returns:
        The valid records in candidate order plus the number of skipped files.

    Raises:
        InvalidImageError: The first invalid candidate when `skip_invalid` is `False`.
    """
    records: list[SourceImageRecord] = []
    skipped_invalid_count = 0
    aggregator = CategoryWarningAggregator(logger)
    for candidate in candidates:
        record = _read_candidate_or_skip(
            candidate,
            skip_invalid=skip_invalid,
            aggregator=aggregator,
        )
        if record is None:
            skipped_invalid_count += 1
        else:
            records.append(record)
        _notify_candidate_scanned(on_candidate_scanned)
    aggregator.emit_summaries(_format_skipped_invalid_summary)
    return ScanResult(records=tuple(records), skipped_invalid_count=skipped_invalid_count)


def _read_candidate_or_skip(
    candidate: DiscoveredFile,
    *,
    skip_invalid: bool,
    aggregator: CategoryWarningAggregator,
) -> SourceImageRecord | None:
    """Return one candidate's record, or `None` after recording why it is skipped.

    Args:
        candidate: The candidate to read.
        skip_invalid: Record the failure and return `None` instead of raising.
        aggregator: Collector that logs the skip and counts it per reason.

    Returns:
        The Source Image record, or `None` when the candidate was skipped.

    Raises:
        InvalidImageError: The candidate's own error when `skip_invalid` is `False`.
    """
    try:
        return read_source_image_record(candidate)
    except InvalidImageError as error:
        if not skip_invalid:
            raise
        # Only the relative POSIX path is recorded, so the DEBUG line never leaks a
        # host filesystem root and the WARNING can stay a plain per-reason count.
        aggregator.record_item(error.reason, candidate.relative_posix_path)
        return None


def _notify_candidate_scanned(
    on_candidate_scanned: collections.abc.Callable[[], None] | None,
) -> None:
    """Invoke the optional per-candidate progress hook."""
    if on_candidate_scanned is not None:
        on_candidate_scanned()


def _format_skipped_invalid_summary(reason: str, count: int) -> str:
    """Render the aggregated Pass-1 skip WARNING for one skip reason and its count."""
    return SKIPPED_INVALID_SUMMARY_TEMPLATE.format(count=count, reason=reason)
