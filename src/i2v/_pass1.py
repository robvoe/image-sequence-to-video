"""Compose the Pass 1 stages into the SequencePlan that Pass 2 renders from."""

from ._dimensions import resolve_aspect_and_dimensions
from ._discovery import discover_candidate_files, scan_source_images
from ._exposure_math import compute_exposure_plan
from ._models import RenderConfig, SequencePlan
from ._timeline import analyze_cadence_and_gaps, compute_slate_frames_per_gap, sort_source_images


def run_pass1(config: RenderConfig) -> SequencePlan:
    """Analyse one input directory into the complete render plan.

    Args:
        config: The render configuration whose sub-holders drive each stage.

    Returns:
        The chronological records with cadence, gaps, canvas, exposure factors,
        and the exact emitted frame and playback totals.

    Raises:
        InvalidImageError: An invalid Source Image occurs without `--skip-invalid`.
        InsufficientSequenceError: Fewer than two valid Source Images remain.
        CadenceInferenceError: No positive cadence is inferable under `slate`.
        AspectMismatchError: Source Images deviate under `--aspect-mismatch fail`.
    """
    # Every stage reads only image headers and EXIF metadata, so this same plan
    # powers both a real encode and the `--dry-run` report.
    candidates = discover_candidate_files(
        config.scan.input_dir,
        recursive=config.scan.recursive,
    )
    scan_result = scan_source_images(candidates, skip_invalid=config.scan.skip_invalid)
    sorted_records = sort_source_images(scan_result.records)
    cadence_analysis = analyze_cadence_and_gaps(
        sorted_records,
        configured_cadence=config.gaps.configured_cadence,
        gap_multiplier=config.gaps.gap_multiplier,
        gap_mode=config.gaps.gap_mode,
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
    )
