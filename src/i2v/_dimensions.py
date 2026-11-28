"""Group Source Image aspect ratios and resolve the output canvas dimensions."""

import collections.abc
import dataclasses

from ._errors import AspectMismatchError
from ._models import (
    EVEN_PIXEL_ALIGNMENT,
    MIN_EXPLICIT_DIMENSION_PIXELS,
    AspectMismatchPolicy,
    DimensionPlan,
    FrameDimensions,
    ResolutionPreset,
    ResolutionSpec,
    SourceImageRecord,
)

# Ratios within 0.5% relative difference count as the same aspect ratio so camera
# even-pixel rounding never splits one shooting orientation into rival groups.
ASPECT_RATIO_TOLERANCE = 0.005
# A ratio at or above square is treated as landscape, so the preset budget is
# spent on its long edge; anything below square is portrait and spends it on width.
LANDSCAPE_ASPECT_RATIO_THRESHOLD = 1.0
# Named presets are edge limits rather than fixed canvases: `long_edge` and
# `short_edge` bound the dominant ratio in either orientation, which is why a
# portrait 2:3 sequence fits 720x1080 inside the same 1280x720 budget.
RESOLUTION_PRESET_EDGE_LIMITS: dict[ResolutionPreset, FrameDimensions] = {
    ResolutionPreset.P720: FrameDimensions(width=1280, height=720),
    ResolutionPreset.P1080: FrameDimensions(width=1920, height=1080),
    ResolutionPreset.P1440: FrameDimensions(width=2560, height=1440),
    ResolutionPreset.P4K: FrameDimensions(width=3840, height=2160),
}


@dataclasses.dataclass(slots=True)
class _AspectRatioGroup:
    """Collect the 0-based indices of records sharing one chronological anchor ratio."""

    anchor_ratio: float
    member_indices: list[int]


def resolve_aspect_and_dimensions(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
    resolution_spec: ResolutionSpec,
    mismatch_policy: AspectMismatchPolicy,
) -> DimensionPlan:
    """Resolve the dominant aspect ratio, the output canvas, and the deviating frames.

    Args:
        sorted_records: The valid Source Images in chronological order; at least
            one record is required.
        resolution_spec: The requested preset or explicit output dimensions.
        mismatch_policy: The conforming policy; `AspectMismatchPolicy.FAIL` aborts
            as soon as one Source Image deviates from the target aspect ratio.

    Returns:
        The plan with the output canvas, the dominant and target aspect ratios,
        and the 0-based indices of the deviating Source Images.

    Raises:
        AspectMismatchError: If Source Images deviate from the target aspect
            ratio and `mismatch_policy` is `AspectMismatchPolicy.FAIL`.
    """
    aspect_groups = _group_records_by_aspect_ratio(sorted_records)
    dominant_group = _select_dominant_group(aspect_groups, sorted_records)
    representative = sorted_records[_select_representative_index(dominant_group, sorted_records)]
    dominant_aspect_ratio = representative.oriented_dimensions.aspect_ratio
    output_dimensions = _resolve_output_dimensions(
        resolution_spec,
        dominant_aspect_ratio,
        representative.oriented_dimensions,
    )
    target_aspect_ratio = _resolve_target_aspect_ratio(
        resolution_spec,
        output_dimensions,
        dominant_aspect_ratio,
    )
    mismatched_indices = _collect_mismatched_indices(sorted_records, target_aspect_ratio)
    if mismatched_indices and mismatch_policy is AspectMismatchPolicy.FAIL:
        raise AspectMismatchError(
            f"Source Images deviating from the target aspect ratio {target_aspect_ratio:.4f} "
            f"by more than {ASPECT_RATIO_TOLERANCE:.1%}: {len(mismatched_indices)}; "
            f"use --aspect-mismatch pad or --aspect-mismatch crop to conform them"
        )
    return DimensionPlan(
        output_dimensions=output_dimensions,
        dominant_aspect_ratio=dominant_aspect_ratio,
        target_aspect_ratio=target_aspect_ratio,
        mismatched_indices=mismatched_indices,
    )


def _group_records_by_aspect_ratio(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
) -> list[_AspectRatioGroup]:
    """Assign each record to the first tolerance-compatible group or open a new one."""
    aspect_groups: list[_AspectRatioGroup] = []
    for index, record in enumerate(sorted_records):
        aspect_ratio = record.oriented_dimensions.aspect_ratio
        matching_group = _find_matching_group(aspect_groups, aspect_ratio)
        if matching_group is None:
            aspect_groups.append(
                _AspectRatioGroup(anchor_ratio=aspect_ratio, member_indices=[index])
            )
            continue
        matching_group.member_indices.append(index)
    return aspect_groups


def _find_matching_group(
    aspect_groups: collections.abc.Sequence[_AspectRatioGroup],
    aspect_ratio: float,
) -> _AspectRatioGroup | None:
    """Return the first group whose anchor ratio is within tolerance of the ratio."""
    return next(
        (
            aspect_group
            for aspect_group in aspect_groups
            if _is_within_aspect_tolerance(aspect_ratio, aspect_group.anchor_ratio)
        ),
        None,
    )


def _is_within_aspect_tolerance(aspect_ratio: float, reference_ratio: float) -> bool:
    """Return whether the ratio differs from the reference by at most the tolerance."""
    return abs(aspect_ratio - reference_ratio) / reference_ratio <= ASPECT_RATIO_TOLERANCE


def _select_dominant_group(
    aspect_groups: collections.abc.Sequence[_AspectRatioGroup],
    sorted_records: collections.abc.Sequence[SourceImageRecord],
) -> _AspectRatioGroup:
    """Return the group winning on member count, then pixel area, then earliest index."""
    # The negated anchor index spells the earliest-index tie-break out instead of
    # relying on the order in which groups happened to be opened.
    return max(
        aspect_groups,
        key=lambda aspect_group: (
            len(aspect_group.member_indices),
            _max_group_pixel_area(aspect_group, sorted_records),
            -aspect_group.member_indices[0],
        ),
    )


def _max_group_pixel_area(
    aspect_group: _AspectRatioGroup,
    sorted_records: collections.abc.Sequence[SourceImageRecord],
) -> int:
    """Return the largest single-image pixel area inside a group."""
    return max(
        sorted_records[index].oriented_dimensions.pixel_area
        for index in aspect_group.member_indices
    )


def _select_representative_index(
    dominant_group: _AspectRatioGroup,
    sorted_records: collections.abc.Sequence[SourceImageRecord],
) -> int:
    """Return the largest-area member index, ties broken by the earliest index."""
    # The negated index spells the earliest-record tie-break out instead of relying
    # on the order in which member indices were appended.
    return max(
        dominant_group.member_indices,
        key=lambda index: (sorted_records[index].oriented_dimensions.pixel_area, -index),
    )


def _resolve_output_dimensions(
    resolution_spec: ResolutionSpec,
    dominant_aspect_ratio: float,
    ceiling_dimensions: FrameDimensions,
) -> FrameDimensions:
    """Return the output canvas for the requested spec, never upscaling a preset."""
    explicit_dimensions = resolution_spec.explicit_dimensions
    if explicit_dimensions is not None:
        return explicit_dimensions
    preset = resolution_spec.preset
    # `preset` is never None once the explicit branch returned (ResolutionSpec holds
    # exactly one of preset/explicit_dimensions); the check only narrows the type for
    # the table lookup, which mypy keys on `ResolutionPreset`.
    edge_limits = RESOLUTION_PRESET_EDGE_LIMITS.get(preset) if preset is not None else None
    if edge_limits is None:
        return _round_to_even_dimensions(ceiling_dimensions.width, ceiling_dimensions.height)
    fitted_width, fitted_height = _fit_aspect_ratio_to_edge_limits(
        dominant_aspect_ratio,
        edge_limits,
    )
    bounded_width, bounded_height = _bound_to_upscale_ceiling(
        fitted_width,
        fitted_height,
        ceiling_dimensions,
    )
    return _round_to_even_dimensions(bounded_width, bounded_height)


def _fit_aspect_ratio_to_edge_limits(
    aspect_ratio: float,
    edge_limits: FrameDimensions,
) -> tuple[float, float]:
    """Return float dimensions preserving the ratio inside the preset edge limits."""
    if aspect_ratio >= LANDSCAPE_ASPECT_RATIO_THRESHOLD:
        bounded_height = min(edge_limits.short_edge, edge_limits.long_edge / aspect_ratio)
        return (bounded_height * aspect_ratio, bounded_height)
    bounded_width = min(edge_limits.short_edge, edge_limits.long_edge * aspect_ratio)
    return (bounded_width, bounded_width / aspect_ratio)


def _bound_to_upscale_ceiling(
    width: float,
    height: float,
    ceiling_dimensions: FrameDimensions,
) -> tuple[float, float]:
    """Return the dimensions scaled down so neither edge exceeds the representative."""
    scale = min(1.0, ceiling_dimensions.width / width, ceiling_dimensions.height / height)
    return (width * scale, height * scale)


def _round_to_even_dimensions(width: float, height: float) -> FrameDimensions:
    """Return the canvas snapped to even edges of at least two pixels."""
    return FrameDimensions(
        width=_round_edge_to_even(width),
        height=_round_edge_to_even(height),
    )


def _round_edge_to_even(pixel_count: float) -> int:
    """Return the nearest even pixel count, never below the minimum canvas edge."""
    aligned_pixel_count = round(pixel_count / EVEN_PIXEL_ALIGNMENT) * EVEN_PIXEL_ALIGNMENT
    return max(MIN_EXPLICIT_DIMENSION_PIXELS, aligned_pixel_count)


def _resolve_target_aspect_ratio(
    resolution_spec: ResolutionSpec,
    output_dimensions: FrameDimensions,
    dominant_aspect_ratio: float,
) -> float:
    """Return the canvas ratio for explicit dimensions and the dominant ratio otherwise."""
    if resolution_spec.explicit_dimensions is None:
        return dominant_aspect_ratio
    return output_dimensions.aspect_ratio


def _collect_mismatched_indices(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
    target_aspect_ratio: float,
) -> frozenset[int]:
    """Return the 0-based indices of the records deviating from the target ratio."""
    return frozenset(
        index
        for index, record in enumerate(sorted_records)
        if not _is_within_aspect_tolerance(
            record.oriented_dimensions.aspect_ratio,
            target_aspect_ratio,
        )
    )
