"""Stream one decoded Source Image at a time from the plan into the video frame sink."""

import logging
import pathlib

import PIL.Image

from ._conform import conform_and_resize_frame
from ._decode import decode_and_orient_image
from ._errors import CliValidationError, InsufficientSequenceError, InvalidImageError
from ._models import (
    AspectMismatchPolicy,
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
from ._slates import render_gap_slate_frame
from ._timeline import compute_pair_elapsed

logger = logging.getLogger(__name__)

# A time-lapse needs at least one adjacent pair, matching the minimum sequence
# length Pass 1 enforces, so a Pass 2 plan that emitted less cannot become a video.
MINIMUM_EMITTED_SOURCE_FRAMES = 2
# `TemporalGap.before_index` is the 1-based position in `plan.sorted_records` (C-7),
# so the loop's 0-based sorted-record index needs one added to name the frame after a gap.
ONE_BASED_INDEX_OFFSET = 1

SKIPPED_DECODE_WARNING = "skipping undecodable Source Image"
PADDED_FRAME_WARNING = "aspect ratio differs from the target canvas; fitted on black bars"
MISSING_OUTPUT_PATH_MESSAGE = (
    "encoding requires an output path, but the render configuration declares none"
)


def run_pass2(
    plan: SequencePlan, config: RenderConfig, frame_sink: FrameSinkProtocol
) -> EncodeResult:
    """Render every planned Video Frame into the sink and report the emitted totals.

    Frames are produced one at a time: each loop iteration rebinds a single decoded
    image and a single frame buffer, so peak memory stays bounded to one Source Image
    and one `rgb24` frame regardless of the sequence length.

    Args:
        plan: The Pass 1 result holding the ordered records and every render quantity.
        config: The render configuration; its output path names the destination video.
        frame_sink: The raw `rgb24` destination owned by the encoder.

    Returns:
        The emitted Source Image, Gap Slate, and total frame counts, the skipped
        decode count, and the destination video path.

    Raises:
        CliValidationError: The configuration carries no output path.
        InvalidImageError: A Source Image cannot be decoded and `--skip-invalid` is off.
        InsufficientSequenceError: Fewer than two Source Images were emitted.
    """
    emitted_source_frames = 0
    emitted_gap_slate_frames = 0
    skipped_decode_count = 0
    last_emitted_record: SourceImageRecord | None = None
    for index, record in enumerate(plan.sorted_records):
        # OQ-2: decode before any slate, so one skipped Source Image emits nothing
        # and stays the non-boundary the next gap is measured from.
        try:
            decoded_image = decode_and_orient_image(record.path)
        except InvalidImageError:
            if not config.scan.skip_invalid:
                raise
            logger.warning(f"{SKIPPED_DECODE_WARNING} {record.relative_posix_path}")
            skipped_decode_count += 1
            continue
        gap = _emitted_boundary_gap(
            last_emitted_record,
            record,
            plan,
            config,
            index,
        )
        if gap is not None:
            emitted_gap_slate_frames += _emit_gap_slate(gap, plan, config, frame_sink)
        frame_sink.write_rgb24_frame(
            _render_source_frame(decoded_image, plan, config, record, index)
        )
        emitted_source_frames += 1
        last_emitted_record = record
    _require_minimum_emitted(emitted_source_frames)
    output_path = _require_output_path(config)
    return EncodeResult(
        emitted_source_frames=emitted_source_frames,
        emitted_gap_slate_frames=emitted_gap_slate_frames,
        total_emitted_frames=emitted_source_frames + emitted_gap_slate_frames,
        skipped_decode_count=skipped_decode_count,
        output_path=output_path,
    )


def _emitted_boundary_gap(
    previous_record: SourceImageRecord | None,
    record: SourceImageRecord,
    plan: SequencePlan,
    config: RenderConfig,
    record_index: int,
) -> TemporalGap | None:
    """Return the Temporal Gap the next emitted frame closes, if it exceeds the threshold."""
    capture_cadence = plan.cadence_analysis.capture_cadence
    if (
        previous_record is None
        or capture_cadence is None
        or config.gaps.gap_mode is not GapMode.SLATE
    ):
        return None
    elapsed = compute_pair_elapsed(previous_record, record)
    if elapsed <= capture_cadence * config.gaps.gap_multiplier:
        return None
    return TemporalGap(
        before_index=record_index + ONE_BASED_INDEX_OFFSET,
        previous_local_time=previous_record.capture_local_time,
        next_local_time=record.capture_local_time,
        skipped_duration=elapsed,
    )


def _emit_gap_slate(
    gap: TemporalGap,
    plan: SequencePlan,
    config: RenderConfig,
    frame_sink: FrameSinkProtocol,
) -> int:
    """Render one slate payload and write it for every Gap Slate frame of the plan."""
    # The slate bytes are rendered once and written repeatedly: replicating the
    # payload into a per-gap list would scale frame memory with the slate duration.
    slate_frame_bytes = render_gap_slate_frame(
        gap,
        plan.dimension_plan.output_dimensions,
        config.overlays.language,
    )
    for _ in range(plan.slate_frames_per_gap):
        frame_sink.write_rgb24_frame(slate_frame_bytes)
    return plan.slate_frames_per_gap


def _render_source_frame(
    decoded_image: PIL.Image.Image,
    plan: SequencePlan,
    config: RenderConfig,
    record: SourceImageRecord,
    index: int,
) -> bytes:
    """Run the exposure, conform, and overlay stages on one decoded Source Image."""
    # Every stage rebinds the same `frame` name, so the previous intermediate image
    # is released before the next one exists.
    frame = decoded_image
    if plan.exposure_plan.enabled:
        frame = apply_exposure_gain(frame, plan.exposure_plan.frame_gains[index])
    frame = conform_and_resize_frame(
        frame,
        plan.dimension_plan.output_dimensions,
        config.output.aspect_mismatch,
        reference_aspect_ratio=plan.dimension_plan.target_aspect_ratio,
    )
    if (
        config.output.aspect_mismatch is AspectMismatchPolicy.PAD
        and index in plan.dimension_plan.mismatched_indices
    ):
        logger.warning(f"{PADDED_FRAME_WARNING}: {record.relative_posix_path}")
    frame = apply_frame_overlays(frame, record.capture_local_time, config.overlays)
    return frame.tobytes()


def _require_output_path(config: RenderConfig) -> pathlib.Path:
    """Return the configured destination video path or reject an encode without one."""
    output_path = config.output.output_path
    if output_path is None:
        raise CliValidationError(MISSING_OUTPUT_PATH_MESSAGE)
    return output_path


def _require_minimum_emitted(emitted_source_frames: int) -> None:
    """Raise `InsufficientSequenceError` when fewer than two frames were emitted."""
    if emitted_source_frames < MINIMUM_EMITTED_SOURCE_FRAMES:
        raise InsufficientSequenceError(
            f"{MINIMUM_EMITTED_SOURCE_FRAMES} decodable Source Images are required, "
            f"emitted {emitted_source_frames}"
        )
