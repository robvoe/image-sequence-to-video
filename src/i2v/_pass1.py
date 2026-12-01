"""Compose the Pass 1 stages into the SequencePlan that Pass 2 renders from."""

import collections.abc

from ._dimensions import resolve_aspect_and_dimensions
from ._discovery import discover_candidate_files, scan_source_images
from ._errors import EmptyCaptureScheduleError
from ._exposure_math import compute_exposure_plan
from ._models import (
    DiscoveredFile,
    RenderConfig,
    ScanResult,
    SequencePlan,
    SourceImageRecord,
    WindowConfig,
)
from ._progress import ProgressController
from ._timeline import analyze_cadence_and_gaps, compute_slate_frames_per_gap, sort_source_images
from ._windows import WeeklySchedule, build_weekly_schedule, is_local_time_retained

# A schedule that retains no minute of the week can never produce a sequence, so
# the run aborts before the header scan instead of reporting an empty image list.
EMPTY_CAPTURE_SCHEDULE_MESSAGE = (
    "the configured Capture Windows leave zero active minutes in the week"
)


def run_pass1(config: RenderConfig, *, progress: ProgressController | None = None) -> SequencePlan:
    """Analyse one input directory into the complete render plan.

    Args:
        config: The render configuration whose sub-holders drive each stage.
        progress: Progress controller owning the Pass 1 bar, or None to account for
            the bar without rendering it.

    Returns:
        The chronological records with cadence, gaps, canvas, exposure factors,
        and the exact emitted frame and playback totals.

    Raises:
        EmptyCaptureScheduleError: The Capture Windows leave zero active minutes.
        InvalidImageError: An invalid Source Image occurs without `--skip-invalid`.
        InsufficientSequenceError: Fewer than two Source Images remain.
        CadenceInferenceError: No positive cadence is inferable under `slate`.
        AspectMismatchError: Source Images deviate under `--aspect-mismatch fail`.
    """
    # The schedule is settled first so an unusable one fails before any file is read.
    schedule = _build_configured_schedule(config.windows)
    candidates = discover_candidate_files(
        config.scan.input_dir,
        recursive=config.scan.recursive,
    )
    scan_result = _scan_candidates_with_progress_bar(candidates, config, progress)
    retained_records = _retain_window_records(scan_result.records, config.windows)
    return _build_sequence_plan(config, scan_result, retained_records, schedule)


def _build_configured_schedule(windows: WindowConfig) -> WeeklySchedule | None:
    """Return the active weekly schedule, or None when no Capture Window is configured.

    Args:
        windows: The configured take and skip rules.

    Returns:
        The active weekly minutes, or None when no rule is configured.

    Raises:
        EmptyCaptureScheduleError: The rules leave zero active minutes in the week.
    """
    if not windows.is_configured:
        return None
    schedule = build_weekly_schedule(windows)
    if schedule.active_minutes == 0:
        raise EmptyCaptureScheduleError(EMPTY_CAPTURE_SCHEDULE_MESSAGE)
    return schedule


def _scan_candidates_with_progress_bar(
    candidates: collections.abc.Sequence[DiscoveredFile],
    config: RenderConfig,
    progress: ProgressController | None,
) -> ScanResult:
    """Read every candidate's metadata while the Pass 1 bar counts them."""
    # The bar's denominator is the materialized candidate list, so it reports an
    # exact `0..N` even when `--skip-invalid` drops files from the record list.
    progress_controller = ProgressController() if progress is None else progress
    with progress_controller.open_pass1_bar(
        total=len(candidates),
        leave=not config.scan.dry_run,
    ) as pass1_bar:
        return scan_source_images(
            candidates,
            skip_invalid=config.scan.skip_invalid,
            on_candidate_scanned=pass1_bar.advance,
        )


def _retain_window_records(
    records: collections.abc.Sequence[SourceImageRecord],
    windows: WindowConfig,
) -> tuple[SourceImageRecord, ...]:
    """Return the records whose local Capture Window rules retain them."""
    # Without configured windows every local time is retained, so one filter keeps
    # a single retention path for both the default and the windowed run.
    return tuple(
        record for record in records if is_local_time_retained(record.capture_local_time, windows)
    )


def _build_sequence_plan(
    config: RenderConfig,
    scan_result: ScanResult,
    retained_records: tuple[SourceImageRecord, ...],
    schedule: WeeklySchedule | None,
) -> SequencePlan:
    """Run the downstream stages over the retained records and assemble the plan."""
    # Every stage reads only image headers and EXIF metadata, so this same plan
    # powers both a real encode and the `--dry-run` report.
    sorted_records = sort_source_images(retained_records)
    cadence_analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=config.gaps.configured_cadence,
        gap_multiplier=config.gaps.gap_multiplier,
        gap_mode=config.gaps.gap_mode,
        schedule=schedule,
    )
    dimension_plan = resolve_aspect_and_dimensions(
        sorted_records,
        config.output.resolution_spec,
        config.output.aspect_mismatch,
    )
    exposure_plan = compute_exposure_plan(
        sorted_records,
        normalize_exposure=config.exposure.normalize_exposure,
        max_ev_shift=config.exposure.max_ev_shift,
    )
    slate_frames_per_gap = compute_slate_frames_per_gap(
        config.gaps.gap_mode,
        config.gaps.gap_slate_seconds,
        config.output.encoding.fps,
    )
    total_video_frames = (
        len(sorted_records) + len(cadence_analysis.temporal_gaps) * slate_frames_per_gap
    )
    playback_duration_seconds = total_video_frames / config.output.encoding.fps
    return SequencePlan(
        sorted_records=sorted_records,
        skipped_invalid_count=scan_result.skipped_invalid_count,
        cadence_analysis=cadence_analysis,
        dimension_plan=dimension_plan,
        exposure_plan=exposure_plan,
        slate_frames_per_gap=slate_frames_per_gap,
        total_video_frames=total_video_frames,
        playback_duration_seconds=playback_duration_seconds,
        filtered_window_count=len(scan_result.records) - len(retained_records),
    )
