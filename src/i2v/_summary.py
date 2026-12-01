"""Format a SequencePlan as the human-readable Pass 1 console report."""

import collections.abc
import datetime

from ._localization import format_human_duration, format_localized_timestamp
from ._models import (
    CaptureWindowRule,
    Language,
    RenderConfig,
    SequencePlan,
    TemporalGap,
    WindowConfig,
)

# The report is one newline-joined block without a trailing newline, so the CLI
# owns line termination when it prints.
LINE_SEPARATOR = "\n"

# Every line below is a module constant so the exact stable English label text has a
# single source that operators and log parsers can grep regardless of `--lang`; only
# the substituted timestamps and durations are localized.
HEADER_TEMPLATE = "Image Sequence: {valid_count} Source Images, {skipped_invalid_count} skipped"
# Capture Window filtering is opt-in, so only a windowed run adds the excluded count;
# the default headline keeps its exact prior wording for existing log parsers.
FILTERED_COUNT_SUFFIX_TEMPLATE = ", {filtered_window_count} filtered"
# ASCII `->` keeps the report copy-pasteable; the U+2192 arrow is reserved for Gap
# Slate frame typography.
SPAN_TEMPLATE = "Span: {first_timestamp} -> {last_timestamp}"
# The configured rules sit next to the span they narrowed, so a reader can tell why
# the retained count is lower than the discovered count.
CAPTURE_WINDOWS_TEMPLATE = "Capture Windows: {windows_spec}"
CAPTURE_WINDOW_TAKE_CLAUSE_TEMPLATE = "take: {expressions}"
CAPTURE_WINDOW_SKIP_CLAUSE_TEMPLATE = "skip: {expressions}"
# Rules inside one clause read as a comma-separated list, while the take and skip
# clauses stay distinguishable as semicolon-separated phrases.
CAPTURE_WINDOW_RULE_SEPARATOR = ", "
CAPTURE_WINDOW_CLAUSE_SEPARATOR = "; "
CADENCE_TEMPLATE = "Capture Cadence: {human_cadence} ({cadence_source})"
# Without a positive cadence no Temporal Gap can be measured, so the report states
# that instead of printing an empty or misleading cadence.
CADENCE_UNKNOWN_LINE = "Capture Cadence: unknown"
# Gaps are counted even under `--gap-mode none`, where no Gap Slate frames are emitted.
TEMPORAL_GAPS_TEMPLATE = "Temporal Gaps: {gap_count}"
# One indented line per Temporal Gap sits directly under the gap count; its one-based
# `before_index` names the Source Image that follows the gap.
GAP_LINE_TEMPLATE = (
    "  before frame {before_index}: {previous_timestamp} -> {next_timestamp}, "
    "skipped {human_duration}"
)
RESOLUTION_TEMPLATE = "Output Resolution: {width}x{height}, mismatched frames: {mismatched_count}"
# Exposure Normalization is opt-in, so the disabled line is the everyday report.
EXPOSURE_DISABLED_LINE = "Exposure Normalization: disabled"
EXPOSURE_ENABLED_TEMPLATE = (
    "Exposure Normalization: enabled, reference EV: {reference_ev}, "
    "missing tags: {missing_exposure_count}, clamped frames: {clamped_frame_count}, "
    "fixed aperture assumed: {assumed_fixed_aperture}"
)
TOTAL_FRAMES_TEMPLATE = "Total Video Frames: {total_video_frames}"
PLAYBACK_DURATION_TEMPLATE = "Playback Duration: {human_duration}"

# The cadence origin word names whether `--cadence` won over median inference.
CADENCE_SOURCE_CONFIGURED = "configured"
CADENCE_SOURCE_INFERRED = "inferred"

# Without usable exposure tags there is no Reference Exposure to report.
REFERENCE_EV_UNAVAILABLE = "n/a"
# One decimal place in EV stops is camera-grade precision without false accuracy.
REFERENCE_EV_DECIMAL_PLACES = 1

# The report spells the aperture flag out so reading it needs no flag knowledge.
APERTURE_ASSUMED_TEXT_BY_FLAG: dict[bool, str] = {True: "yes", False: "no"}


def format_sequence_summary(plan: SequencePlan, config: RenderConfig) -> str:
    """Render the sequence span, continuity, canvas, exposure, and frame totals.

    Args:
        plan: The Pass 1 result to report.
        config: The render configuration supplying the overlay language.

    Returns:
        Newline-joined report lines, without a trailing newline and without any
        absolute filesystem path.
    """
    language = config.overlays.language
    first_record = plan.sorted_records[0]
    last_record = plan.sorted_records[-1]
    lines = [
        _format_header_line(plan, config),
        SPAN_TEMPLATE.format(
            first_timestamp=format_localized_timestamp(
                first_record.capture_local_time,
                language,
            ),
            last_timestamp=format_localized_timestamp(
                last_record.capture_local_time,
                language,
            ),
        ),
        *_format_capture_windows_lines(config.windows),
        _format_cadence_line(plan, language),
        TEMPORAL_GAPS_TEMPLATE.format(gap_count=len(plan.cadence_analysis.temporal_gaps)),
    ]
    lines.extend(_format_gap_line(gap, language) for gap in plan.cadence_analysis.temporal_gaps)
    lines.extend(
        [
            RESOLUTION_TEMPLATE.format(
                width=plan.dimension_plan.output_dimensions.width,
                height=plan.dimension_plan.output_dimensions.height,
                mismatched_count=len(plan.dimension_plan.mismatched_indices),
            ),
            _format_exposure_line(plan),
            TOTAL_FRAMES_TEMPLATE.format(total_video_frames=plan.total_video_frames),
            PLAYBACK_DURATION_TEMPLATE.format(
                human_duration=format_human_duration(
                    datetime.timedelta(seconds=plan.playback_duration_seconds),
                    language,
                ),
            ),
        ]
    )
    return LINE_SEPARATOR.join(lines)


def _format_header_line(plan: SequencePlan, config: RenderConfig) -> str:
    """Render the Image Sequence headline, adding the filtered count for a windowed run."""
    header_line = HEADER_TEMPLATE.format(
        valid_count=len(plan.sorted_records),
        skipped_invalid_count=plan.skipped_invalid_count,
    )
    if not config.windows.is_configured:
        return header_line
    filtered_suffix = FILTERED_COUNT_SUFFIX_TEMPLATE.format(
        filtered_window_count=plan.filtered_window_count
    )
    return f"{header_line}{filtered_suffix}"


def _format_capture_windows_lines(windows: WindowConfig) -> list[str]:
    """Render the configured Capture Window rules as one line, or nothing when unconfigured."""
    if not windows.is_configured:
        return []
    clause_texts: list[str] = []
    if windows.take_rules:
        take_expressions = _join_rule_expressions(windows.take_rules)
        clause_texts.append(
            CAPTURE_WINDOW_TAKE_CLAUSE_TEMPLATE.format(expressions=take_expressions)
        )
    if windows.skip_rules:
        skip_expressions = _join_rule_expressions(windows.skip_rules)
        clause_texts.append(
            CAPTURE_WINDOW_SKIP_CLAUSE_TEMPLATE.format(expressions=skip_expressions)
        )
    windows_spec = CAPTURE_WINDOW_CLAUSE_SEPARATOR.join(clause_texts)
    return [CAPTURE_WINDOWS_TEMPLATE.format(windows_spec=windows_spec)]


def _join_rule_expressions(rules: collections.abc.Sequence[CaptureWindowRule]) -> str:
    """Return the rules' canonical expressions as one comma-separated list."""
    return CAPTURE_WINDOW_RULE_SEPARATOR.join(rule.canonical_expression for rule in rules)


def _format_cadence_line(plan: SequencePlan, language: Language) -> str:
    """Render the Capture Cadence with its configured-or-inferred origin."""
    capture_cadence = plan.cadence_analysis.capture_cadence
    if capture_cadence is None:
        return CADENCE_UNKNOWN_LINE
    cadence_source = (
        CADENCE_SOURCE_CONFIGURED
        if plan.cadence_analysis.cadence_is_configured
        else CADENCE_SOURCE_INFERRED
    )
    return CADENCE_TEMPLATE.format(
        human_cadence=format_human_duration(capture_cadence, language),
        cadence_source=cadence_source,
    )


def _format_gap_line(gap: TemporalGap, language: Language) -> str:
    """Render one Temporal Gap with its boundary timestamps and full skipped time."""
    return GAP_LINE_TEMPLATE.format(
        before_index=gap.before_index,
        previous_timestamp=format_localized_timestamp(gap.previous_local_time, language),
        next_timestamp=format_localized_timestamp(gap.next_local_time, language),
        human_duration=format_human_duration(gap.skipped_duration, language),
    )


def _format_exposure_line(plan: SequencePlan) -> str:
    """Render the Exposure Normalization line for the enabled or disabled plan."""
    exposure_plan = plan.exposure_plan
    if not exposure_plan.enabled:
        return EXPOSURE_DISABLED_LINE
    reference_ev = exposure_plan.reference_exposure_ev
    reference_ev_text = (
        REFERENCE_EV_UNAVAILABLE
        if reference_ev is None
        else f"{reference_ev:.{REFERENCE_EV_DECIMAL_PLACES}f}"
    )
    return EXPOSURE_ENABLED_TEMPLATE.format(
        reference_ev=reference_ev_text,
        missing_exposure_count=exposure_plan.missing_exposure_count,
        clamped_frame_count=exposure_plan.clamped_frame_count,
        assumed_fixed_aperture=APERTURE_ASSUMED_TEXT_BY_FLAG[exposure_plan.assumed_fixed_aperture],
    )
