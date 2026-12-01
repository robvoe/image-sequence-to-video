"""Read Source Image capture metadata from image headers without decoding pixels."""

import contextlib
import datetime
import math
import numbers
import pathlib
import re
import struct

import PIL.ExifTags
import PIL.Image

from ._errors import InvalidImageError
from ._models import DiscoveredFile, ExifExposureTags, FrameDimensions, SourceImageRecord

# EXIF 2.32 tag ids used by Pass 1; the hex literals are the public EXIF names.
ORIENTATION_TAG = 0x0112
EXPOSURE_TIME_TAG = 0x829A
F_NUMBER_TAG = 0x829D
ISO_SPEED_RATINGS_TAG = 0x8827
DATETIME_ORIGINAL_TAG = 0x9003
DATETIME_DIGITIZED_TAG = 0x9004
OFFSET_TIME_ORIGINAL_TAG = 0x9011
OFFSET_TIME_DIGITIZED_TAG = 0x9012
SUBSEC_TIME_ORIGINAL_TAG = 0x9291
SUBSEC_TIME_DIGITIZED_TAG = 0x9292

# Each capture source keeps its timestamp, sub-second, and offset tags together so
# an `*Original` value is never paired with a `*Digitized` companion tag.
CAPTURE_TIMESTAMP_TAG_GROUPS = (
    (DATETIME_ORIGINAL_TAG, SUBSEC_TIME_ORIGINAL_TAG, OFFSET_TIME_ORIGINAL_TAG),
    (DATETIME_DIGITIZED_TAG, SUBSEC_TIME_DIGITIZED_TAG, OFFSET_TIME_DIGITIZED_TAG),
)

# Cameras write `YYYY:MM:DD HH:MM:SS`; any other text is not a usable capture time.
EXIF_DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"

# A sub-second tag is a decimal fraction, so six digits map onto `datetime`
# microseconds; longer fractions are truncated to the microsecond resolution.
SUBSECOND_DIGIT_COUNT = 6

# EXIF orientation values form a closed 1..8 table; anything else is unrotated.
VALID_ORIENTATIONS = frozenset({1, 2, 3, 4, 5, 6, 7, 8})
DEFAULT_ORIENTATION = 1
# Orientations 5..8 describe a frame rotated by 90 degrees, so the stored pixel
# grid must be swapped to report true oriented dimensions.
SWAPPED_ORIENTATIONS = frozenset({5, 6, 7, 8})
# Pillow's TIFF reader already reports `Image.size` through the EXIF orientation, so
# swapping those dimensions again would transpose landscape and portrait records and
# falsify the aspect ratio that output resolution selection is built on.
ORIENTATION_PREAPPLIED_IMAGE_FORMATS = frozenset({"TIFF"})

# `OffsetTime*` is `±HH:MM` from UTC, for example `+02:00` or `-05:00`.
OFFSET_PATTERN = re.compile(r"^([+-])(\d{2}):(\d{2})$")
# Wall-clock offsets beyond these bounds are not real and would raise inside
# `datetime.timezone`, so such tags are treated as absent.
MAX_OFFSET_HOURS = 23
MAX_OFFSET_MINUTES = 59

# Fixed diagnostic categories keep Pillow's raw exceptions out of user-facing
# messages while naming the offending path.
REASON_MISSING_CAPTURE_TIMESTAMP = "missing EXIF capture timestamp"
REASON_UNREADABLE_HEADER = "unreadable image header"
REASON_UNSAFE_IMAGE_DIMENSIONS = "unsafe image dimensions"

# Pillow raises these when a file, its EXIF block, or a tag cannot be parsed;
# the raw library message may embed arbitrary file content, so it is discarded.
HEADER_PARSE_ERRORS = (
    OSError,
    SyntaxError,
    ValueError,
    struct.error,
    TypeError,
    # Its own entry because it derives from `Exception`, not `OSError`: a header
    # declaring absurd dimensions would otherwise escape past a `--skip-invalid` run.
    PIL.Image.DecompressionBombError,
)


def read_source_image_record(candidate: DiscoveredFile) -> SourceImageRecord:
    """Read one candidate's capture metadata from its image header only.

    Args:
        candidate: File discovered by Pass 1.

    Returns:
        The Source Image record with local capture time, offset, oriented
        dimensions, and sanitized exposure tags.

    Raises:
        InvalidImageError: The image header or its EXIF block cannot be read, declares
            unsafe dimensions, or carries no EXIF capture timestamp.
    """
    try:
        with PIL.Image.open(candidate.path) as image:
            exif = image.getexif()
            capture_local_time, capture_offset = _read_capture_timestamp(exif, candidate.path)
            return SourceImageRecord(
                path=candidate.path,
                relative_posix_path=candidate.relative_posix_path,
                capture_local_time=capture_local_time,
                oriented_dimensions=_read_oriented_dimensions(
                    image,
                    _read_orientation(exif),
                ),
                capture_offset=capture_offset,
                exposure_tags=_read_exposure_tags(exif),
            )
    except HEADER_PARSE_ERRORS as error:
        reason = (
            REASON_UNSAFE_IMAGE_DIMENSIONS
            if isinstance(error, PIL.Image.DecompressionBombError)
            else REASON_UNREADABLE_HEADER
        )
        raise InvalidImageError(candidate.path, reason) from error


def _lookup_exif_tag(exif: PIL.Image.Exif, tag: int) -> object:
    """Return a tag value from the EXIF sub-IFD, falling back to the root IFD."""
    sub_ifd: dict[int, object] = exif.get_ifd(PIL.ExifTags.IFD.Exif)
    value: object = sub_ifd.get(tag)
    if value is not None:
        return value
    root_value: object = exif.get(tag)
    return root_value


def _read_capture_timestamp(
    exif: PIL.Image.Exif,
    image_path: pathlib.Path,
) -> tuple[datetime.datetime, datetime.timedelta | None]:
    """Return the naive capture time and its offset from the first usable tag group."""
    for timestamp_tag, subsecond_tag, offset_tag in CAPTURE_TIMESTAMP_TAG_GROUPS:
        local_time = _parse_exif_datetime(_lookup_exif_tag(exif, timestamp_tag))
        if local_time is None:
            continue
        capture_local_time = local_time.replace(
            microsecond=_read_subsecond_microseconds(_lookup_exif_tag(exif, subsecond_tag))
        )
        return capture_local_time, _parse_exif_offset(_lookup_exif_tag(exif, offset_tag))
    raise InvalidImageError(image_path, REASON_MISSING_CAPTURE_TIMESTAMP)


def _parse_exif_datetime(value: object) -> datetime.datetime | None:
    """Parse an EXIF timestamp, returning `None` for absent or malformed text."""
    text = _strip_exif_text(value)
    if text is None:
        return None
    with contextlib.suppress(ValueError):
        return datetime.datetime.strptime(text, EXIF_DATETIME_FORMAT)
    return None


def _read_subsecond_microseconds(value: object) -> int:
    """Return a sub-second tag as microseconds, right-padding its digits."""
    text = _strip_exif_text(value)
    # A sub-second tag is an ASCII decimal fraction; Unicode digits that
    # `str.isdecimal()` also accepts (Arabic-Indic, fullwidth) or `int()` rejects
    # outright (superscripts) are not EXIF fractions and read as no sub-second.
    if text is None or not text.isascii() or not text.isdecimal():
        return 0
    padded_digits = text.ljust(SUBSECOND_DIGIT_COUNT, "0")[:SUBSECOND_DIGIT_COUNT]
    return int(padded_digits)


def _parse_exif_offset(value: object) -> datetime.timedelta | None:
    """Return a well-formed `±HH:MM` offset, otherwise `None`."""
    text = _strip_exif_text(value)
    if text is None:
        return None
    match = OFFSET_PATTERN.match(text)
    if match is None:
        return None
    sign, hours_text, minutes_text = match.groups()
    hours = int(hours_text)
    minutes = int(minutes_text)
    if hours > MAX_OFFSET_HOURS or minutes > MAX_OFFSET_MINUTES:
        return None
    offset = datetime.timedelta(hours=hours, minutes=minutes)
    return -offset if sign == "-" else offset


def _strip_exif_text(value: object) -> str | None:
    """Return non-empty text with EXIF NUL and whitespace padding removed."""
    if not isinstance(value, str):
        return None
    text = value.replace("\x00", " ").strip()
    return text or None


def _read_orientation(exif: PIL.Image.Exif) -> int:
    """Return the root IFD orientation, defaulting to unrotated for absent or invalid values."""
    value: object = exif.get(ORIENTATION_TAG)
    if isinstance(value, int) and value in VALID_ORIENTATIONS:
        return value
    return DEFAULT_ORIENTATION


def _read_oriented_dimensions(image: PIL.Image.Image, orientation: int) -> FrameDimensions:
    """Return the true oriented dimensions implied by an EXIF orientation."""
    if image.format in ORIENTATION_PREAPPLIED_IMAGE_FORMATS:
        return FrameDimensions(width=image.width, height=image.height)
    if orientation in SWAPPED_ORIENTATIONS:
        return FrameDimensions(width=image.height, height=image.width)
    return FrameDimensions(width=image.width, height=image.height)


def _read_exposure_tags(exif: PIL.Image.Exif) -> ExifExposureTags:
    """Return the sanitized exposure parameters used for Exposure Normalization."""
    return ExifExposureTags(
        exposure_time_seconds=_coerce_positive_float(_lookup_exif_tag(exif, EXPOSURE_TIME_TAG)),
        f_number=_coerce_positive_float(_lookup_exif_tag(exif, F_NUMBER_TAG)),
        iso_speed=_coerce_positive_float(_lookup_exif_tag(exif, ISO_SPEED_RATINGS_TAG)),
    )


def _coerce_positive_float(value: object) -> float | None:
    """Return the first positive finite number of a tag value, otherwise `None`."""
    if isinstance(value, (tuple, list)):
        for element in value:
            number = _coerce_positive_number(element)
            if number is not None:
                return number
        return None
    return _coerce_positive_number(value)


def _coerce_positive_number(value: object) -> float | None:
    """Return a positive finite float, otherwise `None`.

    EXIF rationals can carry a NaN or an infinity; Pass 1 must keep going and treat
    such a tag as absent.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    # Pillow normalizes a zero-denominator EXIF rational to NaN on read, which the
    # finite check below already drops.
    with contextlib.suppress(OverflowError, ValueError):
        number = float(value)
        if math.isfinite(number) and number > 0:
            return number
    return None
