"""Discover candidate Source Image files and read their capture metadata."""

import collections.abc
import logging
import pathlib

from ._errors import InvalidImageError
from ._exif import read_source_image_record
from ._models import DiscoveredFile, ScanResult, SourceImageRecord

logger = logging.getLogger(__name__)

# Raster formats accepted as Source Images; matching is case-insensitive because
# cameras write uppercase rollover names such as `IMG_0001.JPG`.
IMAGE_FILE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".png"})

# `**/*` descends into every subdirectory, `*` stays on the top level only.
RECURSIVE_GLOB_PATTERN = "**/*"
TOP_LEVEL_GLOB_PATTERN = "*"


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
) -> ScanResult:
    """Read every candidate's capture metadata in the given order.

    Args:
        candidates: Discovered files, normally in relative POSIX path order.
        skip_invalid: Warn and skip invalid files instead of failing fast.

    Returns:
        The valid records in candidate order plus the number of skipped files.

    Raises:
        InvalidImageError: The first invalid candidate when `skip_invalid` is `False`.
    """
    records: list[SourceImageRecord] = []
    skipped_invalid_count = 0
    for candidate in candidates:
        try:
            records.append(read_source_image_record(candidate))
        except InvalidImageError as error:
            if not skip_invalid:
                raise
            logger.warning(
                "Skipping invalid Source Image %s (%s)",
                candidate.relative_posix_path,
                error,
            )
            skipped_invalid_count += 1
    return ScanResult(records=tuple(records), skipped_invalid_count=skipped_invalid_count)
