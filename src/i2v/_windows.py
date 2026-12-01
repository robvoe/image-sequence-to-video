"""Parse Capture Window rules, build the active weekly schedule, and integrate active time."""

import collections.abc
import dataclasses
import datetime

from ._errors import CliValidationError
from ._models import (
    MINUTES_PER_DAY,
    SECONDS_PER_HOUR,
    SECONDS_PER_MINUTE,
    WEEKDAY_INDEX_COUNT,
    CaptureWindowRule,
    SourceImageRecord,
    WindowConfig,
)

# A recurring weekly Capture Window schedule addresses every minute of a
# Monday-first week, and every measurement of it stays in whole microseconds so
# schedule arithmetic never drifts the way binary floats would.
MICROSECONDS_PER_SECOND = 1_000_000
MINUTES_PER_HOUR = SECONDS_PER_HOUR // SECONDS_PER_MINUTE
HOURS_PER_DAY = MINUTES_PER_DAY // MINUTES_PER_HOUR
MICROSECONDS_PER_MINUTE = SECONDS_PER_MINUTE * MICROSECONDS_PER_SECOND
MICROSECONDS_PER_DAY = MICROSECONDS_PER_MINUTE * MINUTES_PER_DAY
MINUTES_PER_WEEK = MINUTES_PER_DAY * WEEKDAY_INDEX_COUNT
MICROSECONDS_PER_WEEK = MICROSECONDS_PER_MINUTE * MINUTES_PER_WEEK
FULL_WEEK_INTERVALS: tuple[tuple[int, int], ...] = ((0, MINUTES_PER_WEEK),)

# Capture Window weekdays are the English three-letter names in Monday-first
# order, deliberately independent of the overlay `--lang` localization.
WEEKDAY_NAMES: tuple[str, ...] = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
WEEKDAY_INDICES: dict[str, int] = {
    weekday_name: weekday_index for weekday_index, weekday_name in enumerate(WEEKDAY_NAMES)
}
ALL_WEEKDAYS = frozenset(range(WEEKDAY_INDEX_COUNT))

# An expression is `[<weekdays>] [<HH:MM>-<HH:MM>]`, so these are the only
# separators and field widths its grammar allows.
COMPONENT_SEPARATOR = " "
WEEKDAY_LIST_SEPARATOR = ","
WEEKDAY_RANGE_SEPARATOR = "-"
CLOCK_RANGE_SEPARATOR = "-"
CLOCK_SEPARATOR = ":"
CLOCK_FIELD_WIDTH = 2
# `24:00` closes a day, so it is the highest readable clock time but never a range start.
MAXIMUM_CLOCK_HOUR = HOURS_PER_DAY
# A full-day time range narrows nothing, so the canonical form omits it; a rule
# whose weekday and time components are both complete keeps its time range so the
# expression stays non-empty and re-parseable.
FULL_DAY_BOUNDS: tuple[int, int] = (0, MINUTES_PER_DAY)
FULL_WEEK_TIME_EXPRESSION = "00:00-24:00"

# Active elapsed time never goes negative, so a non-advancing pair contributes zero.
ZERO_DURATION = datetime.timedelta(0)
# The split-instant integral is exactly 7-day periodic, so one weekly period holds
# every value the span can reach and bounds the candidate search for any span length.
ONE_WEEK_HORIZON = datetime.timedelta(weeks=1)


@dataclasses.dataclass(frozen=True, slots=True)
class WeeklySchedule:
    """Describe the active Capture Window minutes of a Monday-first week."""

    intervals: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        previous_end_minute = 0
        for interval_index, (start_minute, end_minute) in enumerate(self.intervals):
            if not 0 <= start_minute < end_minute <= MINUTES_PER_WEEK:
                raise ValueError(
                    f"intervals must be half-open minute spans within 0..{MINUTES_PER_WEEK}, "
                    f"received {self.intervals}"
                )
            if interval_index > 0 and start_minute <= previous_end_minute:
                raise ValueError(
                    "intervals must be sorted, disjoint and merged minute spans, "
                    f"received {self.intervals}"
                )
            previous_end_minute = end_minute

    @property
    def active_minutes(self) -> int:
        """Return the number of active minutes in the week."""
        return sum(end_minute - start_minute for start_minute, end_minute in self.intervals)

    @property
    def is_full_week(self) -> bool:
        """Return whether every minute of the week is active."""
        return self.intervals == FULL_WEEK_INTERVALS


def parse_capture_window_rule(raw_expression: str) -> CaptureWindowRule:
    """Parse one recurring local Capture Window expression.

    Args:
        raw_expression: `[<weekdays>] [<HH:MM>-<HH:MM>]` with at least one component.

    Returns:
        The rule carrying the normalized lowercase canonical expression.

    Raises:
        CliValidationError: If the expression does not match the documented grammar.
    """
    weekdays_text, time_text = _split_expression(raw_expression)
    weekdays = (
        ALL_WEEKDAYS if weekdays_text is None else _parse_weekdays(weekdays_text, raw_expression)
    )
    start_minute, end_minute = (
        FULL_DAY_BOUNDS if time_text is None else _parse_time_range(time_text, raw_expression)
    )
    return CaptureWindowRule(
        raw_expression=raw_expression,
        canonical_expression=_format_canonical_expression(weekdays, start_minute, end_minute),
        weekdays=weekdays,
        start_minute=start_minute,
        end_minute=end_minute,
    )


def _split_expression(raw_expression: str) -> tuple[str | None, str | None]:
    """Split an expression into its weekday and time components."""
    components = raw_expression.split()
    if not components:
        raise _invalid_expression(
            raw_expression,
            "an expression needs a weekday component, a time range, or both",
        )
    if len(components) > 2:
        raise _invalid_expression(
            raw_expression,
            "expected at most a weekday component and a time range",
        )
    if len(components) == 1:
        single_component = components[0]
        if CLOCK_SEPARATOR in single_component:
            return (None, single_component)
        return (single_component, None)
    weekdays_text, time_text = components
    if CLOCK_SEPARATOR in weekdays_text or CLOCK_SEPARATOR not in time_text:
        raise _invalid_expression(
            raw_expression,
            "expected the weekday component before the time range",
        )
    return (weekdays_text, time_text)


def _parse_weekdays(weekdays_text: str, raw_expression: str) -> frozenset[int]:
    """Return the weekday indices listed by a comma-separated weekday component."""
    weekdays: set[int] = set()
    for day_component in weekdays_text.split(WEEKDAY_LIST_SEPARATOR):
        weekdays.update(_parse_day_component(day_component, raw_expression))
    return frozenset(weekdays)


def _parse_day_component(day_component: str, raw_expression: str) -> set[int]:
    """Return the weekday indices of one single day or inclusive range."""
    bounds = day_component.split(WEEKDAY_RANGE_SEPARATOR)
    if len(bounds) == 1:
        return {_weekday_index(bounds[0], raw_expression)}
    if len(bounds) == 2:
        first_index = _weekday_index(bounds[0], raw_expression)
        last_index = _weekday_index(bounds[1], raw_expression)
        # Ranges run forward through the week, so `fri-mon` covers four weekdays.
        day_count = (last_index - first_index) % WEEKDAY_INDEX_COUNT + 1
        return {(first_index + offset) % WEEKDAY_INDEX_COUNT for offset in range(day_count)}
    raise _invalid_expression(
        raw_expression,
        f"weekday component {day_component!r} is neither a day nor a range",
    )


def _weekday_index(day_name: str, raw_expression: str) -> int:
    """Return the Monday-first weekday index of one three-letter English name."""
    weekday_index = WEEKDAY_INDICES.get(day_name.lower())
    if weekday_index is None:
        raise _invalid_expression(
            raw_expression,
            f"unknown weekday name {day_name!r}; expected one of {sorted(WEEKDAY_INDICES)}",
        )
    return weekday_index


def _parse_time_range(time_text: str, raw_expression: str) -> tuple[int, int]:
    """Return the half-open minute bounds of an `<HH:MM>-<HH:MM>` time range."""
    bounds = time_text.split(CLOCK_RANGE_SEPARATOR)
    if len(bounds) != 2:
        raise _invalid_expression(
            raw_expression,
            f"time range {time_text!r} is not <HH:MM>-<HH:MM>",
        )
    start_minute = _parse_clock_minute(bounds[0], raw_expression)
    end_minute = _parse_clock_minute(bounds[1], raw_expression)
    if start_minute >= MINUTES_PER_DAY:
        raise _invalid_expression(
            raw_expression,
            f"a time range must start in 00:00..23:59, received {bounds[0]!r}",
        )
    if end_minute > MINUTES_PER_DAY:
        raise _invalid_expression(
            raw_expression,
            f"a time range must end by 24:00, received {bounds[1]!r}",
        )
    if start_minute == end_minute:
        raise _invalid_expression(
            raw_expression,
            f"a time range must advance the clock, received {time_text!r}",
        )
    # A range ending at `00:00` closes the same day it starts, so it addresses exactly
    # the minutes of its `24:00` spelling and is normalised to that one representation.
    normalised_end_minute = MINUTES_PER_DAY if end_minute == 0 else end_minute
    return (start_minute, normalised_end_minute)


def _parse_clock_minute(clock_text: str, raw_expression: str) -> int:
    """Return the minute of day of an `<HH:MM>` clock reading, where `24:00` is end of day."""
    hour_text, separator, minute_text = clock_text.partition(CLOCK_SEPARATOR)
    if (
        separator != CLOCK_SEPARATOR
        or len(hour_text) != CLOCK_FIELD_WIDTH
        or len(minute_text) != CLOCK_FIELD_WIDTH
        or not _is_ascii_digits(hour_text)
        or not _is_ascii_digits(minute_text)
    ):
        raise _invalid_expression(raw_expression, f"clock time {clock_text!r} is not <HH:MM>")
    hour = int(hour_text)
    minute = int(minute_text)
    if hour > MAXIMUM_CLOCK_HOUR or minute >= MINUTES_PER_HOUR:
        raise _invalid_expression(
            raw_expression,
            f"clock time {clock_text!r} lies outside 00:00..24:00",
        )
    return hour * MINUTES_PER_HOUR + minute


def _is_ascii_digits(text: str) -> bool:
    """Return whether a text consists of ASCII decimal digits only."""
    # `int()` also accepts non-ASCII Unicode digits, which must never turn a
    # mistyped clock reading into a valid Capture Window.
    return text.isascii() and text.isdecimal()


def _format_canonical_expression(
    weekdays: frozenset[int],
    start_minute: int,
    end_minute: int,
) -> str:
    """Return the normalized lowercase expression of one rule."""
    components: list[str] = []
    if weekdays != ALL_WEEKDAYS:
        components.append(_format_weekdays(weekdays))
    if (start_minute, end_minute) != FULL_DAY_BOUNDS:
        components.append(
            f"{_format_clock_minute(start_minute)}-{_format_clock_minute(end_minute)}"
        )
    if not components:
        # The grammar requires at least one component, so an all-week rule keeps its
        # full-day time range instead of collapsing to an empty expression.
        return FULL_WEEK_TIME_EXPRESSION
    return COMPONENT_SEPARATOR.join(components)


def _format_weekdays(weekdays: frozenset[int]) -> str:
    """Return the weekday set as comma-separated single days and contiguous ranges."""
    runs: list[list[int]] = []
    for weekday in sorted(weekdays):
        if runs and weekday == runs[-1][1] + 1:
            runs[-1][1] = weekday
            continue
        runs.append([weekday, weekday])
    last_weekday = WEEKDAY_INDEX_COUNT - 1
    if len(runs) > 1 and runs[0][0] == 0 and runs[-1][1] == last_weekday:
        # A run reaching both ends of the week is one range across the week boundary.
        wrap_run = [runs[-1][0], runs[0][1]]
        runs = [wrap_run, *runs[1:-1]]
    return WEEKDAY_LIST_SEPARATOR.join(_format_weekday_run(run) for run in runs)


def _format_weekday_run(run: list[int]) -> str:
    """Return one weekday run as a single name or a range."""
    first_index, last_index = run
    first_name = WEEKDAY_NAMES[first_index]
    if first_index == last_index:
        return first_name
    return f"{first_name}{WEEKDAY_RANGE_SEPARATOR}{WEEKDAY_NAMES[last_index]}"


def _format_clock_minute(minute_of_day: int) -> str:
    """Return an `<HH:MM>` clock reading for a minute of day."""
    hour = minute_of_day // MINUTES_PER_HOUR
    minute = minute_of_day % MINUTES_PER_HOUR
    return f"{hour:02d}{CLOCK_SEPARATOR}{minute:02d}"


def _invalid_expression(raw_expression: str, detail: str) -> CliValidationError:
    """Build the CLI usage error naming the rejected expression and its defect."""
    return CliValidationError(f"invalid Capture Window expression {raw_expression!r}: {detail}")


def build_weekly_schedule(windows: WindowConfig) -> WeeklySchedule:
    """Return the active weekly minutes: the take rules union minus the skip rules union."""
    take_spans = _collect_rule_spans(windows.take_rules)
    take_intervals = FULL_WEEK_INTERVALS if not take_spans else _merge_intervals(take_spans)
    skip_intervals = _merge_intervals(_collect_rule_spans(windows.skip_rules))
    return WeeklySchedule(intervals=_subtract_intervals(take_intervals, skip_intervals))


def _collect_rule_spans(
    rules: collections.abc.Sequence[CaptureWindowRule],
) -> tuple[tuple[int, int], ...]:
    """Return the weekly minute spans of every rule, before merging."""
    return tuple(span for rule in rules for span in _rule_spans(rule))


def _rule_spans(rule: CaptureWindowRule) -> tuple[tuple[int, int], ...]:
    """Return the weekly minute spans one rule activates under start-weekday ownership."""
    spans: list[tuple[int, int]] = []
    for weekday in sorted(rule.weekdays):
        day_start_minute = weekday * MINUTES_PER_DAY
        if rule.start_minute < rule.end_minute:
            spans.append((day_start_minute + rule.start_minute, day_start_minute + rule.end_minute))
            continue
        spans.append((day_start_minute + rule.start_minute, day_start_minute + MINUTES_PER_DAY))
        next_day_start_minute = (day_start_minute + MINUTES_PER_DAY) % MINUTES_PER_WEEK
        spans.append((next_day_start_minute, next_day_start_minute + rule.end_minute))
    # A range ending exactly at its owned day's midnight activates nothing after it, and
    # an empty span would violate the schedule's half-open invariant.
    return tuple(span for span in spans if span[0] < span[1])


def _merge_intervals(
    spans: collections.abc.Iterable[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Return the spans sorted, with overlapping and adjacent spans merged."""
    merged: list[tuple[int, int]] = []
    for start_minute, end_minute in sorted(spans):
        if merged and start_minute <= merged[-1][1]:
            previous_start_minute, previous_end_minute = merged[-1]
            merged[-1] = (previous_start_minute, max(previous_end_minute, end_minute))
            continue
        merged.append((start_minute, end_minute))
    return tuple(merged)


def _subtract_intervals(
    minuend: tuple[tuple[int, int], ...],
    subtrahend: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    """Return the merged spans of `minuend` that lie outside every `subtrahend` span."""
    remaining = list(minuend)
    for skip_start_minute, skip_end_minute in subtrahend:
        carved: list[tuple[int, int]] = []
        for start_minute, end_minute in remaining:
            if skip_end_minute <= start_minute or skip_start_minute >= end_minute:
                carved.append((start_minute, end_minute))
                continue
            if start_minute < skip_start_minute:
                carved.append((start_minute, skip_start_minute))
            if end_minute > skip_end_minute:
                carved.append((skip_end_minute, end_minute))
        remaining = carved
    return tuple(remaining)


def is_local_time_retained(
    capture_local_time: datetime.datetime,
    windows: WindowConfig,
) -> bool:
    """Return whether the local capture time falls inside the active Capture Windows.

    Args:
        capture_local_time: The naive camera wall-clock capture time, to the microsecond.
        windows: The configured take and skip rules.

    Returns:
        True when no take rule is configured or at least one accepts the time, and
        no skip rule rejects it.
    """
    if windows.take_rules and not any(
        _rule_contains_local_time(rule, capture_local_time) for rule in windows.take_rules
    ):
        return False
    return not any(
        _rule_contains_local_time(rule, capture_local_time) for rule in windows.skip_rules
    )


def _rule_contains_local_time(
    rule: CaptureWindowRule,
    capture_local_time: datetime.datetime,
) -> bool:
    """Return whether one rule covers the local time under start-weekday ownership."""
    weekday = capture_local_time.weekday()
    microseconds_of_day = _microseconds_of_day(capture_local_time)
    start_microseconds = rule.start_minute * MICROSECONDS_PER_MINUTE
    end_microseconds = rule.end_minute * MICROSECONDS_PER_MINUTE
    if rule.start_minute < rule.end_minute:
        return (
            weekday in rule.weekdays
            and start_microseconds <= microseconds_of_day < end_microseconds
        )
    # A midnight-wrapping range spans from its listed weekday into the next one, so
    # the early minutes of a weekday belong to the preceding day.
    if weekday in rule.weekdays and microseconds_of_day >= start_microseconds:
        return True
    owning_weekday = (weekday - 1) % WEEKDAY_INDEX_COUNT
    return owning_weekday in rule.weekdays and microseconds_of_day < end_microseconds


def _microseconds_of_day(local_time: datetime.datetime) -> int:
    """Return the microseconds elapsed since local midnight."""
    return (
        (local_time.hour * MINUTES_PER_HOUR + local_time.minute) * MICROSECONDS_PER_MINUTE
        + local_time.second * MICROSECONDS_PER_SECOND
        + local_time.microsecond
    )


def integrate_active_schedule(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule: WeeklySchedule,
    *,
    windows_configured: bool,
) -> datetime.timedelta:
    """Return the elapsed time inside the active weekly schedule between two Source Images.

    Args:
        previous: The chronologically earlier Source Image.
        current: The chronologically later Source Image.
        schedule: The active weekly schedule.
        windows_configured: Whether any Capture Window rule is configured; when it
            is False the plain wall-clock elapsed time is returned unchanged.

    Returns:
        The active elapsed time, which is never negative and never longer than the
        wall-clock elapsed time.
    """
    wall_clock_elapsed = _pair_elapsed(previous, current)
    if not windows_configured:
        return wall_clock_elapsed
    # `_pair_elapsed` already picks the basis the schedule integral uses (true instants
    # when both offsets are present, naive local times otherwise), so one non-increasing
    # test covers both branches. Comparing naive local times here instead would zero a
    # forward autumn-fold pair whose local clock reads backwards, and it outranks the
    # full-week shortcut so no negative sample can reach the cadence estimator.
    if wall_clock_elapsed <= ZERO_DURATION:
        return ZERO_DURATION
    if schedule.is_full_week:
        return wall_clock_elapsed
    previous_offset = previous.capture_offset
    current_offset = current.capture_offset
    if previous_offset is None or current_offset is None:
        return _integrate_local_span(
            previous.capture_local_time,
            current.capture_local_time,
            schedule,
        )
    previous_instant = previous.capture_local_time - previous_offset
    current_instant = current.capture_local_time - current_offset
    if previous_offset == current_offset:
        return _integrate_local_span(
            previous_instant + previous_offset,
            current_instant + previous_offset,
            schedule,
        )
    return _minimum_split_active_elapsed(
        previous_instant,
        current_instant,
        previous_offset,
        current_offset,
        schedule,
    )


def _minimum_split_active_elapsed(
    previous_instant: datetime.datetime,
    current_instant: datetime.datetime,
    previous_offset: datetime.timedelta,
    current_offset: datetime.timedelta,
    schedule: WeeklySchedule,
) -> datetime.timedelta:
    """Return the least active time over every candidate local clock transition instant."""
    # EXIF cannot reveal when inside the pair's span the local clock changed, so the
    # active time is minimized over every split instant that could produce the least
    # reading instead of over two whole-span readings that both include a repeated hour.
    search_end = min(current_instant, previous_instant + ONE_WEEK_HORIZON)
    candidate_instants = {previous_instant, current_instant}
    for offset in (previous_offset, current_offset):
        candidate_instants.update(
            _boundary_split_instants(previous_instant, search_end, offset, schedule)
        )
    # Both assumed clocks advance at the same rate, so the split integral is
    # piecewise linear and its minimum lies at an endpoint or a crossing of either
    # assumed clock through an active boundary; those candidates are exhaustive.
    return min(
        _integrate_local_span(
            previous_instant + previous_offset,
            candidate_instant + previous_offset,
            schedule,
        )
        + _integrate_local_span(
            candidate_instant + current_offset,
            current_instant + current_offset,
            schedule,
        )
        for candidate_instant in candidate_instants
    )


def _boundary_split_instants(
    span_start: datetime.datetime,
    span_end: datetime.datetime,
    offset: datetime.timedelta,
    schedule: WeeklySchedule,
) -> set[datetime.datetime]:
    """Return the instants where one assumed local clock crosses an active boundary."""
    span_microseconds = _microseconds_since_week_epoch(span_end) - _microseconds_since_week_epoch(
        span_start
    )
    start_position = _microseconds_since_week_epoch(span_start + offset) % MICROSECONDS_PER_WEEK
    instants: set[datetime.datetime] = set()
    for interval_start_minute, interval_end_minute in schedule.intervals:
        for boundary_minute in (interval_start_minute, interval_end_minute):
            boundary_position = boundary_minute * MICROSECONDS_PER_MINUTE
            # A boundary already behind the span start recurs next week, so the
            # modulo distance is the first crossing at or after the span start.
            split_microseconds = (boundary_position - start_position) % MICROSECONDS_PER_WEEK
            if split_microseconds <= span_microseconds:
                instants.add(span_start + datetime.timedelta(microseconds=split_microseconds))
    return instants


def _pair_elapsed(
    previous: SourceImageRecord,
    current: SourceImageRecord,
) -> datetime.timedelta:
    """Return the true-instant elapsed time when both offsets are known, else the local one."""
    # Duplicate of the shared elapsed-time rule, kept here so the module dependency edge
    # stays one-way.
    previous_offset = previous.capture_offset
    current_offset = current.capture_offset
    if previous_offset is None or current_offset is None:
        return current.capture_local_time - previous.capture_local_time
    return (current.capture_local_time - current_offset) - (
        previous.capture_local_time - previous_offset
    )


def _integrate_local_span(
    local_start: datetime.datetime,
    local_end: datetime.datetime,
    schedule: WeeklySchedule,
) -> datetime.timedelta:
    """Return the active schedule time inside one naive local wall-clock span."""
    if local_end <= local_start:
        return ZERO_DURATION
    start_week, start_position = divmod(
        _microseconds_since_week_epoch(local_start),
        MICROSECONDS_PER_WEEK,
    )
    end_week, end_position = divmod(
        _microseconds_since_week_epoch(local_end),
        MICROSECONDS_PER_WEEK,
    )
    if start_week == end_week:
        return datetime.timedelta(
            microseconds=_active_microseconds_within(schedule, start_position, end_position)
        )
    # Whole weeks between the endpoints repeat the same pattern, so a ten-year span
    # costs the same handful of interval arithmetic steps as a one-week span.
    active_microseconds = _active_microseconds_within(
        schedule,
        start_position,
        MICROSECONDS_PER_WEEK,
    )
    active_microseconds += (
        (end_week - start_week - 1) * schedule.active_minutes * MICROSECONDS_PER_MINUTE
    )
    active_microseconds += _active_microseconds_within(schedule, 0, end_position)
    return datetime.timedelta(microseconds=active_microseconds)


def _active_microseconds_within(
    schedule: WeeklySchedule,
    start_position: int,
    end_position: int,
) -> int:
    """Return the active microseconds inside a half-open week-relative position span."""
    active_microseconds = 0
    for interval_start_minute, interval_end_minute in schedule.intervals:
        overlap_start = max(start_position, interval_start_minute * MICROSECONDS_PER_MINUTE)
        overlap_end = min(end_position, interval_end_minute * MICROSECONDS_PER_MINUTE)
        if overlap_end > overlap_start:
            active_microseconds += overlap_end - overlap_start
    return active_microseconds


def _microseconds_since_week_epoch(local_time: datetime.datetime) -> int:
    """Return the microseconds since Monday 00:00 of the week the local time belongs to."""
    # `0001-01-01` is a Monday in the proleptic Gregorian calendar, so counting whole
    # days from it lands every week boundary on Monday midnight.
    week_epoch_day_index = local_time.toordinal() - 1
    return week_epoch_day_index * MICROSECONDS_PER_DAY + _microseconds_of_day(local_time)
