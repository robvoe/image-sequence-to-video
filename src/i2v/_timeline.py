"""Order Source Images chronologically and infer Capture Cadence with Temporal Gaps."""

import collections.abc
import dataclasses
import datetime
import logging

from ._errors import CadenceInferenceError, InsufficientSequenceError
from ._models import CadenceAnalysis, GapMode, SourceImageRecord, TemporalGap
from ._windows import WeeklySchedule, integrate_active_schedule

logger = logging.getLogger(__name__)

# Chronological ordering and cadence inference both need at least one adjacent
# pair, so fewer than two valid Source Images cannot form a sequence at all.
MINIMUM_SEQUENCE_LENGTH = 2
# A Gap Slate must stay visible for at least one Video Frame; a positive but tiny
# `gap_slate_seconds * fps` product would otherwise round down to invisible.
MINIMUM_GAP_SLATE_FRAMES = 1
# Only a strictly positive cadence can measure Temporal Gaps.
ZERO_DURATION = datetime.timedelta(0)
# A gap sits between the 0-based sorted pair index `p` and `p + 1`, and
# `TemporalGap.before_index` is the one-based position `p + 2` of the Source Image
# that follows the gap.
FOLLOWING_FRAME_INDEX_OFFSET = 2
UNMEASURABLE_CADENCE_WARNING = (
    "cannot infer a positive Capture Cadence; continuing without Temporal Gap detection"
)


@dataclasses.dataclass(frozen=True, slots=True)
class _PairElapsedTimes:
    """Hold each adjacent pair's active-schedule and wall-clock elapsed times."""

    # The Capture Cadence median and the Temporal Gap test only count time inside the
    # active Capture Windows, while a Gap Slate keeps showing the outage the camera
    # really skipped, so both readings of every pair are kept side by side.
    active: tuple[datetime.timedelta, ...]
    wall_clock: tuple[datetime.timedelta, ...]


def compute_pair_elapsed(
    previous: SourceImageRecord,
    current: SourceImageRecord,
) -> datetime.timedelta:
    """Return the elapsed time between two adjacent Source Images' capture times.

    Both capture times are compared as true UTC instants only when both records
    carry a `capture_offset`; otherwise the difference of the naive local
    wall-clock times is used.

    Args:
        previous: The chronologically earlier Source Image.
        current: The chronologically later Source Image.

    Returns:
        The elapsed interval, which is negative when the pair is out of order.
    """
    pair_instants = _true_capture_instants((previous, current))
    if pair_instants is None:
        return current.capture_local_time - previous.capture_local_time
    previous_instant, current_instant = pair_instants
    return current_instant - previous_instant


def compute_pair_active_elapsed(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule: WeeklySchedule | None = None,
    *,
    windows_configured: bool = False,
) -> datetime.timedelta:
    """Return the elapsed time inside the active Capture Windows between two Source Images.

    Args:
        previous: The chronologically earlier Source Image.
        current: The chronologically later Source Image.
        schedule: The active weekly schedule, or None when no schedule is in play.
        windows_configured: Whether any Capture Window rule is configured; a
            supplied schedule is only integrated when it is True.

    Returns:
        The active elapsed time when Capture Windows apply, otherwise the plain
        wall-clock elapsed time.
    """
    if windows_configured and schedule is not None:
        return integrate_active_schedule(
            previous,
            current,
            schedule,
            windows_configured=windows_configured,
        )
    return compute_pair_elapsed(previous, current)


def sort_source_images(
    records: collections.abc.Sequence[SourceImageRecord],
) -> tuple[SourceImageRecord, ...]:
    """Return the Source Images sorted ascending by capture time.

    Args:
        records: The valid Source Images in discovery order.

    Returns:
        The records in chronological order, ties broken by relative POSIX path.

    Raises:
        InsufficientSequenceError: If fewer than two records are supplied.
    """
    _require_minimum_sequence(records)
    true_instants = _true_capture_instants(records)
    if true_instants is None:
        # A single unknown offset makes the whole sequence fall back to local time.
        return tuple(sorted(records, key=_capture_local_time_and_path))
    return _sort_by_true_instant(records, true_instants)


def analyze_cadence_and_gaps(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
    *,
    configured_cadence: datetime.timedelta | None,
    gap_multiplier: float,
    gap_mode: GapMode,
    schedule: WeeklySchedule | None = None,
) -> CadenceAnalysis:
    """Infer or honour the Capture Cadence and detect every Temporal Gap.

    Args:
        sorted_records: Source Images in chronological order.
        configured_cadence: Explicit Capture Cadence override, or None to infer.
        gap_multiplier: Threshold multiplier; a pair is a gap when its elapsed
            time is strictly greater than `gap_multiplier * cadence`.
        gap_mode: Gap handling mode; it only decides the failure behaviour when
            no positive cadence can be inferred.
        schedule: The active weekly schedule; supplying it measures every pair
            inside the active Capture Windows only, so scheduled exclusions never
            form a Temporal Gap.

    Returns:
        The effective cadence, whether it was configured, and the detected gaps.

    Raises:
        InsufficientSequenceError: If fewer than two records are supplied.
        CadenceInferenceError: If the cadence must be inferred but is not
            positive and `gap_mode` is `GapMode.SLATE`.
    """
    _require_minimum_sequence(sorted_records)
    pair_elapsed_times = _compute_pair_elapsed_times(sorted_records, schedule)
    if configured_cadence is not None:
        return _build_cadence_analysis(
            sorted_records,
            pair_elapsed_times,
            configured_cadence,
            gap_multiplier,
            cadence_is_configured=True,
        )
    inferred_cadence = _compute_median_duration(pair_elapsed_times.active)
    if inferred_cadence <= ZERO_DURATION:
        return _resolve_unmeasurable_cadence(gap_mode)
    return _build_cadence_analysis(
        sorted_records,
        pair_elapsed_times,
        inferred_cadence,
        gap_multiplier,
        cadence_is_configured=False,
    )


def compute_slate_frames_per_gap(
    gap_mode: GapMode,
    gap_slate_seconds: float,
    fps: float,
) -> int:
    """Return the number of Video Frames one Gap Slate occupies.

    Args:
        gap_mode: Gap handling mode; `GapMode.NONE` disables Gap Slates.
        gap_slate_seconds: Playback duration of one Gap Slate in seconds.
        fps: Output playback frame rate.

    Returns:
        Zero when slates are disabled, otherwise at least one frame.
    """
    if gap_mode == GapMode.NONE:
        return 0
    return max(MINIMUM_GAP_SLATE_FRAMES, round(gap_slate_seconds * fps))


def _require_minimum_sequence(records: collections.abc.Sequence[SourceImageRecord]) -> None:
    """Raise `InsufficientSequenceError` when fewer than two records are supplied."""
    if len(records) < MINIMUM_SEQUENCE_LENGTH:
        raise InsufficientSequenceError(
            f"at least {MINIMUM_SEQUENCE_LENGTH} valid Source Images are required, "
            f"received {len(records)}"
        )


def _true_capture_instants(
    records: collections.abc.Sequence[SourceImageRecord],
) -> tuple[datetime.datetime, ...] | None:
    """Return every record's true UTC capture instant, or None if any offset is unknown."""
    true_instants: list[datetime.datetime] = []
    for record in records:
        true_instant = record.capture_instant_utc
        if true_instant is None:
            return None
        true_instants.append(true_instant)
    return tuple(true_instants)


def _sort_by_true_instant(
    records: collections.abc.Sequence[SourceImageRecord],
    true_instants: collections.abc.Sequence[datetime.datetime],
) -> tuple[SourceImageRecord, ...]:
    """Return the records ordered by true instant, ties broken by relative POSIX path."""
    ordering_keys = [
        (true_instant, record.relative_posix_path)
        for true_instant, record in zip(true_instants, records, strict=True)
    ]
    ordered_indices = sorted(range(len(records)), key=lambda index: ordering_keys[index])
    return tuple(records[index] for index in ordered_indices)


def _capture_local_time_and_path(record: SourceImageRecord) -> tuple[datetime.datetime, str]:
    """Return the naive local capture time and the relative POSIX path."""
    return (record.capture_local_time, record.relative_posix_path)


def _compute_pair_elapsed_times(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
    schedule: WeeklySchedule | None,
) -> _PairElapsedTimes:
    """Return each adjacent pair's active-schedule and wall-clock elapsed times."""
    if schedule is None:
        # Without a Capture Window schedule both readings describe the same interval,
        # so every pair is measured once and the immutable tuple is shared.
        wall_clock_elapsed = _compute_wall_clock_elapsed(sorted_records)
        return _PairElapsedTimes(active=wall_clock_elapsed, wall_clock=wall_clock_elapsed)
    return _PairElapsedTimes(
        active=_compute_active_elapsed(sorted_records, schedule),
        wall_clock=_compute_wall_clock_elapsed(sorted_records),
    )


def _compute_wall_clock_elapsed(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
) -> tuple[datetime.timedelta, ...]:
    """Return every adjacent pair's wall-clock elapsed time."""
    return tuple(
        compute_pair_elapsed(previous, current)
        for previous, current in zip(sorted_records, sorted_records[1:], strict=False)
    )


def _compute_active_elapsed(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
    schedule: WeeklySchedule,
) -> tuple[datetime.timedelta, ...]:
    """Return every adjacent pair's elapsed time inside the active Capture Windows."""
    return tuple(
        compute_pair_active_elapsed(
            previous,
            current,
            schedule,
            windows_configured=True,
        )
        for previous, current in zip(sorted_records, sorted_records[1:], strict=False)
    )


def _compute_median_duration(
    elapsed_intervals: collections.abc.Sequence[datetime.timedelta],
) -> datetime.timedelta:
    """Return the middle interval, or the mean of the two middle intervals."""
    ordered_intervals = sorted(elapsed_intervals)
    middle_index = len(ordered_intervals) // 2
    if len(ordered_intervals) % 2 == 1:
        return ordered_intervals[middle_index]
    middle_pair_mean = (ordered_intervals[middle_index - 1] + ordered_intervals[middle_index]) / 2
    return middle_pair_mean


def _build_cadence_analysis(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
    pair_elapsed_times: _PairElapsedTimes,
    capture_cadence: datetime.timedelta,
    gap_multiplier: float,
    *,
    cadence_is_configured: bool,
) -> CadenceAnalysis:
    """Assemble the analysis with the gaps measured against the effective cadence."""
    return CadenceAnalysis(
        capture_cadence=capture_cadence,
        cadence_is_configured=cadence_is_configured,
        temporal_gaps=_detect_temporal_gaps(
            sorted_records,
            pair_elapsed_times,
            capture_cadence,
            gap_multiplier,
        ),
    )


def _detect_temporal_gaps(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
    pair_elapsed_times: _PairElapsedTimes,
    capture_cadence: datetime.timedelta,
    gap_multiplier: float,
) -> tuple[TemporalGap, ...]:
    """Return every pair whose active elapsed time exceeds the jitter threshold."""
    gap_threshold = capture_cadence * gap_multiplier
    temporal_gaps: list[TemporalGap] = []
    for pair_index, active_elapsed in enumerate(pair_elapsed_times.active):
        if active_elapsed > gap_threshold:
            temporal_gaps.append(
                TemporalGap(
                    before_index=pair_index + FOLLOWING_FRAME_INDEX_OFFSET,
                    previous_local_time=sorted_records[pair_index].capture_local_time,
                    next_local_time=sorted_records[pair_index + 1].capture_local_time,
                    # The Gap Slate reports the time the camera really skipped, so a gap
                    # spanning excluded Capture Windows still shows the whole outage.
                    skipped_duration=pair_elapsed_times.wall_clock[pair_index],
                )
            )
    return tuple(temporal_gaps)


def _resolve_unmeasurable_cadence(gap_mode: GapMode) -> CadenceAnalysis:
    """Fail under `GapMode.SLATE`, otherwise warn and report an absent cadence."""
    if gap_mode == GapMode.SLATE:
        raise CadenceInferenceError(
            "cannot infer a positive Capture Cadence from the capture timestamps; "
            "supply --cadence or use --gap-mode none"
        )
    logger.warning(UNMEASURABLE_CADENCE_WARNING)
    return CadenceAnalysis(
        capture_cadence=None,
        cadence_is_configured=False,
        temporal_gaps=(),
    )
