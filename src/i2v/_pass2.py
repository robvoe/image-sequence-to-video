"""Stream Source Images into the video frame sink from a bounded Pass-2 worker pool."""

import collections
import collections.abc
import concurrent.futures
import dataclasses
import datetime
import logging

from ._conform import conform_and_resize_frame
from ._decode import decode_and_orient_image
from ._errors import InsufficientSequenceError, InvalidImageError, require_output_path
from ._models import (
    EncodeResult,
    FrameSinkProtocol,
    GapMode,
    RenderConfig,
    SequencePlan,
    SourceImageRecord,
    TemporalGap,
)
from ._normalize import apply_exposure_gain
from ._overlays import apply_frame_overlays
from ._progress import ProgressBarHandle, ProgressController
from ._slates import render_gap_slate_frame
from ._timeline import compute_pair_active_elapsed, compute_pair_elapsed
from ._warnings import CategoryWarningAggregator
from ._windows import WeeklySchedule, build_weekly_schedule

logger = logging.getLogger(__name__)

# A time-lapse needs at least one adjacent pair, matching the minimum sequence
# length Pass 1 enforces, so a Pass 2 plan that emitted less cannot become a video.
MINIMUM_EMITTED_SOURCE_FRAMES = 2
# A Temporal Gap sits before the one-based position of the Source Image that follows
# it, so naming that frame needs one added to the 0-based sorted-record index.
ONE_BASED_INDEX_OFFSET = 1
# Two frames per worker let one decoded frame wait for the sink while the next renders,
# and stop decoded frames from piling up ahead of the strictly sequential writer.
IN_FLIGHT_FRAMES_PER_WORKER = 2
# Every Pass-2 decode skip shares one category, so the end-of-Pass-2 summary stays a
# single WARNING no matter how many Source Images failed or why they failed.
DECODE_SKIP_CATEGORY = "skipped undecodable Source Image"


@dataclasses.dataclass(frozen=True, slots=True)
class _BoundaryGapContext:
    """Hold the inputs that decide whether a boundary emits a Gap Slate."""

    capture_cadence: datetime.timedelta | None
    gap_mode: GapMode
    gap_multiplier: float
    schedule: WeeklySchedule | None
    # Whether Capture Windows apply, so a missing schedule is never mistaken for the
    # full week when the boundary's active elapsed time is integrated.
    windows_configured: bool


@dataclasses.dataclass(frozen=True, slots=True)
class _FrameOutcome:
    """Report one planned Source Image's rendered frame or its decode failure."""

    record: SourceImageRecord
    record_index: int
    result: bytes | InvalidImageError


def run_pass2(
    plan: SequencePlan,
    config: RenderConfig,
    frame_sink: FrameSinkProtocol,
    *,
    progress: ProgressController | None = None,
) -> EncodeResult:
    """Render every planned Video Frame into the sink and report the emitted totals.

    The coordinator thread owns the sink, the warning aggregator, and the progress
    bar; worker threads only turn one Source Image into `rgb24` bytes, so frames
    reach the encoder in strict sequence order whatever order they complete in.

    Args:
        plan: The Pass 1 result holding the ordered records and every render quantity.
        config: The render configuration; its output path names the destination video.
        frame_sink: The raw `rgb24` destination owned by the encoder.
        progress: Progress controller owning the Pass 2 bar, or None to account for
            the bar without rendering it.

    Returns:
        The emitted Source Image, Gap Slate, and total frame counts, the skipped
        decode count, and the destination video path.

    Raises:
        CliValidationError: The configuration carries no output path.
        InvalidImageError: A Source Image cannot be decoded and `--skip-invalid` is off.
        InsufficientSequenceError: Fewer than two Source Images were emitted.
    """
    progress_controller = ProgressController() if progress is None else progress
    with progress_controller.open_pass2_bar(total=plan.total_video_frames) as pass2_bar:
        return _FrameStreamer(plan, config, frame_sink, pass2_bar).stream()


def _build_boundary_gap_context(
    plan: SequencePlan,
    config: RenderConfig,
) -> _BoundaryGapContext:
    """Collect the Capture Window schedule and gap thresholds of this render run."""
    windows_configured = config.windows.is_configured
    return _BoundaryGapContext(
        capture_cadence=plan.cadence_analysis.capture_cadence,
        gap_mode=config.gaps.gap_mode,
        gap_multiplier=config.gaps.gap_multiplier,
        schedule=build_weekly_schedule(config.windows) if windows_configured else None,
        windows_configured=windows_configured,
    )


class _FrameStreamer:
    """Write every rendered Video Frame into the sink in strict sequence order."""

    def __init__(
        self,
        plan: SequencePlan,
        config: RenderConfig,
        frame_sink: FrameSinkProtocol,
        pass2_bar: ProgressBarHandle,
    ) -> None:
        self._plan = plan
        self._config = config
        self._frame_sink = frame_sink
        self._pass2_bar = pass2_bar
        self._gap_context = _build_boundary_gap_context(plan, config)
        # Suffix sums of the Gap Slates Pass 1 planned, so one decode skip can restate
        # the bar's remaining total without rescanning the sequence.
        self._planned_slate_suffix_sums = _planned_slate_suffix_sums(
            plan.sorted_records,
            self._gap_context,
            plan.slate_frames_per_gap,
        )
        self._decode_skips = CategoryWarningAggregator(logger)
        self._emitted_source_frames = 0
        self._emitted_gap_slate_frames = 0
        self._skipped_decode_count = 0
        self._last_emitted_record: SourceImageRecord | None = None

    def stream(self) -> EncodeResult:
        """Stream every planned Video Frame into the sink and report the emitted totals."""
        for frame_outcome in _iter_frame_outcomes(self._plan, self._config):
            self._handle_frame_outcome(frame_outcome)
        # A sequence that lost too many frames should state why before it fails.
        self._decode_skips.emit_summaries(_format_decode_skip_summary)
        _require_minimum_emitted(self._emitted_source_frames)
        output_path = require_output_path(self._config.output.output_path)
        return EncodeResult(
            emitted_source_frames=self._emitted_source_frames,
            emitted_gap_slate_frames=self._emitted_gap_slate_frames,
            total_emitted_frames=self._emitted_source_frames + self._emitted_gap_slate_frames,
            skipped_decode_count=self._skipped_decode_count,
            output_path=output_path,
        )

    def _handle_frame_outcome(self, frame_outcome: _FrameOutcome) -> None:
        """Sink one rendered frame or drop the record with its decode failure."""
        render_result = frame_outcome.result
        if isinstance(render_result, InvalidImageError):
            self._drop_unrecoverable_record(
                frame_outcome.record,
                frame_outcome.record_index,
                render_result,
            )
            return
        gap = _emitted_boundary_gap(
            self._last_emitted_record,
            frame_outcome.record,
            frame_outcome.record_index,
            self._gap_context,
        )
        if gap is not None:
            self._emit_gap_slate(gap)
        self._frame_sink.write_rgb24_frame(render_result)
        self._pass2_bar.advance()
        self._emitted_source_frames += 1
        self._last_emitted_record = frame_outcome.record

    def _drop_unrecoverable_record(
        self,
        record: SourceImageRecord,
        record_index: int,
        failure: InvalidImageError,
    ) -> None:
        """Count one undecodable Source Image and restate the bar's remaining total."""
        # A skipped record stays outside the emitted sequence, so the next boundary gap
        # is measured from the last Source Image that really reached the sink.
        self._decode_skips.record_item(
            DECODE_SKIP_CATEGORY,
            record.relative_posix_path,
            detail=failure.reason,
        )
        self._skipped_decode_count += 1
        self._pass2_bar.set_total(self._reconciled_total_after_skip(record_index))

    def _reconciled_total_after_skip(self, record_index: int) -> int:
        """Return the frame total still expected after dropping one Source Image."""
        records = self._plan.sorted_records
        emitted_so_far = self._emitted_source_frames + self._emitted_gap_slate_frames
        next_record_index = record_index + 1
        if next_record_index == len(records):
            return emitted_so_far
        # The skip may create a boundary gap, merge two planned gaps into one, or drop a
        # planned gap together with the record that carried it, so the surviving bridge
        # is recomputed and only the slates of the untouched suffix are reused.
        bridge_gap = _emitted_boundary_gap(
            self._last_emitted_record,
            records[next_record_index],
            next_record_index,
            self._gap_context,
        )
        bridge_slate_frames = 0 if bridge_gap is None else self._plan.slate_frames_per_gap
        remaining_source_frames = len(records) - next_record_index
        return (
            emitted_so_far
            + bridge_slate_frames
            + remaining_source_frames
            + self._planned_slate_suffix_sums[next_record_index]
        )

    def _emit_gap_slate(self, gap: TemporalGap) -> None:
        """Write the slate payload once for every Gap Slate frame of the boundary."""
        # The slate bytes are rendered once and written repeatedly: replicating the
        # payload into a per-gap list would scale frame memory with the slate duration.
        slate_frame_bytes = render_gap_slate_frame(
            gap,
            self._plan.dimension_plan.output_dimensions,
            self._config.overlays.language,
        )
        for _ in range(self._plan.slate_frames_per_gap):
            self._frame_sink.write_rgb24_frame(slate_frame_bytes)
            self._pass2_bar.advance()
        self._emitted_gap_slate_frames += self._plan.slate_frames_per_gap


def _iter_frame_outcomes(
    plan: SequencePlan,
    config: RenderConfig,
) -> collections.abc.Iterator[_FrameOutcome]:
    """Yield each Source Image's rendered frame or decode failure in sequence order."""
    workers = config.execution.workers
    if workers == 1:
        yield from _iter_serial_frame_outcomes(plan, config)
        return
    yield from _iter_pooled_frame_outcomes(plan, config, workers)


def _iter_serial_frame_outcomes(
    plan: SequencePlan,
    config: RenderConfig,
) -> collections.abc.Iterator[_FrameOutcome]:
    """Render one Source Image at a time, keeping exactly one frame in flight."""
    for record_index, record in enumerate(plan.sorted_records):
        yield _render_frame_outcome(record, record_index, plan, config)


def _iter_pooled_frame_outcomes(
    plan: SequencePlan,
    config: RenderConfig,
    workers: int,
) -> collections.abc.Iterator[_FrameOutcome]:
    """Render Source Images on `workers` threads while retiring finished frames in order."""
    records = plan.sorted_records
    max_in_flight = workers * IN_FLIGHT_FRAMES_PER_WORKER
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
    in_flight: collections.deque[concurrent.futures.Future[_FrameOutcome]] = collections.deque()
    next_index = 0
    try:
        while next_index < len(records) and len(in_flight) < max_in_flight:
            in_flight.append(
                _submit_source_frame(executor, records[next_index], next_index, plan, config)
            )

            next_index += 1
        while in_flight:
            # The oldest future is always the next frame of the sequence, so waiting for
            # it keeps the emitted order strict however quickly later frames finish.
            retired_future = in_flight.popleft()
            yield retired_future.result()
            # Submitting only after the retired frame has been written or dropped is what
            # holds the lookahead at the documented bound instead of the pool's queue.
            while next_index < len(records) and len(in_flight) < max_in_flight:
                in_flight.append(
                    _submit_source_frame(executor, records[next_index], next_index, plan, config)
                )

                next_index += 1
    finally:
        # A failed decode or a broken pipe must not strand threads still rendering the
        # lookahead, so every pending future is cancelled and the pool is drained.
        for pending_future in in_flight:
            pending_future.cancel()
        executor.shutdown(wait=True)


def _submit_source_frame(
    executor: concurrent.futures.ThreadPoolExecutor,
    record: SourceImageRecord,
    record_index: int,
    plan: SequencePlan,
    config: RenderConfig,
) -> concurrent.futures.Future[_FrameOutcome]:
    """Queue one Source Image for rendering and return its future outcome."""
    return executor.submit(_render_frame_outcome, record, record_index, plan, config)


def _render_frame_outcome(
    record: SourceImageRecord,
    record_index: int,
    plan: SequencePlan,
    config: RenderConfig,
) -> _FrameOutcome:
    """Render one frame and capture a decode failure the way `--skip-invalid` allows.

    Args:
        record: The Source Image to render.
        record_index: The record's 0-based position in the sorted sequence.
        plan: The Pass 1 result supplying the canvas and exposure factors.
        config: The render configuration supplying the conform and overlay settings.

    Returns:
        The rendered frame bytes, or the decode failure that dropped the Source Image.

    Raises:
        InvalidImageError: The decode failed and `--skip-invalid` is off.
    """
    try:
        frame_bytes = _render_source_frame(record, record_index, plan, config)
    except InvalidImageError as error:
        if not config.scan.skip_invalid:
            raise
        return _FrameOutcome(record=record, record_index=record_index, result=error)
    return _FrameOutcome(record=record, record_index=record_index, result=frame_bytes)


def _render_source_frame(
    record: SourceImageRecord,
    record_index: int,
    plan: SequencePlan,
    config: RenderConfig,
) -> bytes:
    """Run the decode, exposure, conform, and overlay stages on one Source Image."""
    # Every stage rebinds the same `frame` name, so the previous intermediate image is
    # released before the next one exists and one worker holds one frame at a time.
    frame = decode_and_orient_image(record.path)
    if plan.exposure_plan.enabled:
        frame = apply_exposure_gain(frame, plan.exposure_plan.frame_gains[record_index])
    # Exposure Normalization precedes conforming so the blurred backdrop is derived from
    # the normalized frame, while Overlays follow it so no overlay is blurred.
    frame = conform_and_resize_frame(
        frame,
        plan.dimension_plan.output_dimensions,
        config.output.aspect_mismatch,
        pad_config=config.output.padding,
        reference_aspect_ratio=plan.dimension_plan.target_aspect_ratio,
    )
    frame = apply_frame_overlays(frame, record.capture_local_time, config.overlays)
    return frame.tobytes()


def _emitted_boundary_gap(
    previous_record: SourceImageRecord | None,
    record: SourceImageRecord,
    record_index: int,
    gap_context: _BoundaryGapContext,
) -> TemporalGap | None:
    """Return the Temporal Gap the record closes when its active elapsed time exceeds the limit."""
    capture_cadence = gap_context.capture_cadence
    if (
        previous_record is None
        or capture_cadence is None
        or gap_context.gap_mode is not GapMode.SLATE
    ):
        return None
    active_elapsed = compute_pair_active_elapsed(
        previous_record,
        record,
        gap_context.schedule,
        windows_configured=gap_context.windows_configured,
    )
    if active_elapsed <= capture_cadence * gap_context.gap_multiplier:
        return None
    return TemporalGap(
        before_index=record_index + ONE_BASED_INDEX_OFFSET,
        previous_local_time=previous_record.capture_local_time,
        next_local_time=record.capture_local_time,
        # The slate reports the time the camera really skipped, so an outage spanning
        # excluded Capture Windows still shows its whole wall-clock duration.
        skipped_duration=compute_pair_elapsed(previous_record, record),
    )


def _planned_slate_suffix_sums(
    records: collections.abc.Sequence[SourceImageRecord],
    gap_context: _BoundaryGapContext,
    slate_frames_per_gap: int,
) -> tuple[int, ...]:
    """Return, per record index, the planned Gap Slate frames from that pair onwards."""
    suffix_sums = [0] * len(records)
    # Walking backwards turns each pair's planned slate count into one O(1) addition,
    # so a decode skip can restate the bar total from a suffix sum instead of a rescan.
    for record_index in range(len(records) - 2, -1, -1):
        pair_gap = _emitted_boundary_gap(
            records[record_index],
            records[record_index + 1],
            record_index + 1,
            gap_context,
        )
        pair_frames = 0 if pair_gap is None else slate_frames_per_gap
        suffix_sums[record_index] = suffix_sums[record_index + 1] + pair_frames
    return tuple(suffix_sums)


def _format_decode_skip_summary(category: str, count: int) -> str:
    """Render the single end-of-Pass-2 decode-skip summary line."""
    return f"{category}: {count}"


def _require_minimum_emitted(emitted_source_frames: int) -> None:
    """Raise `InsufficientSequenceError` when fewer than two frames were emitted."""
    if emitted_source_frames < MINIMUM_EMITTED_SOURCE_FRAMES:
        raise InsufficientSequenceError(
            f"{MINIMUM_EMITTED_SOURCE_FRAMES} decodable Source Images are required, "
            f"emitted {emitted_source_frames}"
        )
