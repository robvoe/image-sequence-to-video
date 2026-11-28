"""Format localized timestamps, human durations, and Gap Slate text."""

import datetime

from ._models import Language

# Weekday names come from explicit tables because strftime("%a") follows the
# process OS locale; the rendered overlay text must not change with LANG/LC_ALL.
ENGLISH_WEEKDAY_NAMES = (
    "Mon",
    "Tue",
    "Wed",
    "Thu",
    "Fri",
    "Sat",
    "Sun",
)
GERMAN_WEEKDAY_NAMES = (
    "Mo",
    "Di",
    "Mi",
    "Do",
    "Fr",
    "Sa",
    "So",
)
WEEKDAY_NAMES_BY_LANGUAGE: dict[Language, tuple[str, ...]] = {
    Language.EN: ENGLISH_WEEKDAY_NAMES,
    Language.DE: GERMAN_WEEKDAY_NAMES,
}

# A zero-length Temporal Gap must still read as elapsed time, so the smallest
# reported duration is one second.
MINIMUM_DURATION_SECONDS = 1
SECONDS_PER_MINUTE = 60
SECONDS_PER_HOUR = 3600
SECONDS_PER_DAY = 86400

# Only the day token is localized; h, m, and s are shared with --cadence notation.
DAY_UNIT_BY_LANGUAGE: dict[Language, str] = {
    Language.EN: "d",
    Language.DE: "T",
}
HOUR_UNIT = "h"
MINUTE_UNIT = "m"
SECOND_UNIT = "s"

GAP_SLATE_HEADER_LABEL_BY_LANGUAGE: dict[Language, str] = {
    Language.EN: "GAP",
    Language.DE: "LÜCKE",
}
# U+00B7 MIDDLE DOT flanked by single spaces separates the Gap Slate label from
# the skipped duration.
GAP_SLATE_HEADER_SEPARATOR = " \u00b7 "
# The skipped duration reads as a positive increment, so it carries a leading plus.
GAP_SLATE_DURATION_SIGN = "+"
# U+2192 RIGHTWARDS ARROW flanked by single spaces joins the range timestamps.
GAP_SLATE_RANGE_SEPARATOR = " \u2192 "


def format_localized_timestamp(
    capture_local_time: datetime.datetime,
    language: Language,
) -> str:
    """Format a capture wall-clock time as a localized weekday, date, and 24-hour time."""
    weekday_name = WEEKDAY_NAMES_BY_LANGUAGE[language][capture_local_time.weekday()]
    clock_text = f"{capture_local_time.hour:02d}:{capture_local_time.minute:02d}"
    if language == Language.DE:
        date_text = (
            f"{capture_local_time.day:02d}.{capture_local_time.month:02d}"
            f".{capture_local_time.year:04d}"
        )
        return f"{weekday_name} {date_text} {clock_text}"
    return f"{weekday_name} {capture_local_time.date().isoformat()} {clock_text}"


def format_human_duration(duration: datetime.timedelta, language: Language) -> str:
    """Format a duration as its non-zero day, hour, minute, and second components.

    Round to the nearest whole second and report at least one second, so
    non-positive durations render as ``1s``.

    Args:
        duration: Elapsed time to report.
        language: Localization language; only the day unit is localized.

    Returns:
        The non-zero components joined by single spaces, such as ``2d 3h 4m 5s``.
    """
    total_seconds = max(MINIMUM_DURATION_SECONDS, round(duration.total_seconds()))
    days, remainder = divmod(total_seconds, SECONDS_PER_DAY)
    hours, remainder = divmod(remainder, SECONDS_PER_HOUR)
    minutes, seconds = divmod(remainder, SECONDS_PER_MINUTE)
    day_unit = DAY_UNIT_BY_LANGUAGE[language]
    components: list[str] = []
    if days:
        components.append(f"{days}{day_unit}")
    if hours:
        components.append(f"{hours}{HOUR_UNIT}")
    if minutes:
        components.append(f"{minutes}{MINUTE_UNIT}")
    if seconds:
        components.append(f"{seconds}{SECOND_UNIT}")
    return " ".join(components)


def format_gap_slate_header(skipped_duration: datetime.timedelta, language: Language) -> str:
    """Format the Gap Slate header line with the localized label and skipped duration."""
    header_label = GAP_SLATE_HEADER_LABEL_BY_LANGUAGE[language]
    human_duration = format_human_duration(skipped_duration, language)
    return f"{header_label}{GAP_SLATE_HEADER_SEPARATOR}{GAP_SLATE_DURATION_SIGN}{human_duration}"


def format_gap_slate_range(
    previous_local_time: datetime.datetime,
    next_local_time: datetime.datetime,
    language: Language,
) -> str:
    """Format the Gap Slate range line from the two boundary capture timestamps."""
    previous_text = format_localized_timestamp(previous_local_time, language)
    next_text = format_localized_timestamp(next_local_time, language)
    return f"{previous_text}{GAP_SLATE_RANGE_SEPARATOR}{next_text}"
