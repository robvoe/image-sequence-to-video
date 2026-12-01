"""Compute per-frame EV shifts and linear-light gains for Exposure Normalization."""

import collections.abc
import logging
import math

import numpy

from ._models import ExposurePlan, SourceImageRecord
from ._warnings import CategoryWarningAggregator

logger = logging.getLogger(__name__)

# ADR-0001 anchors the Reference Exposure at the 90th percentile so a sequence
# starting at night never blows out the brightest captured highlights.
REFERENCE_EXPOSURE_PERCENTILE = 90.0
# EV_100 is the exposure value at ISO 100, so the ISO term is log2(ISO / 100).
ISO_REFERENCE_SPEED = 100.0
# A camera without an EXIF FNumber still yields exact relative shifts for any
# constant focal ratio, and 1.0 keeps that arithmetic free of rounding.
FIXED_APERTURE_F_NUMBER = 1.0
# A frame without usable exposure tags keeps its recorded pixels unchanged.
IDENTITY_EV_SHIFT = 0.0
IDENTITY_GAIN = 1.0
# Gains are linear-light multipliers, so one stop of shift doubles that light.
GAIN_BASE = 2.0
# Each missing-tag image becomes one DEBUG line, while a single aggregated
# WARNING keeps Pass-1 console volume constant however long the sequence grows.
MISSING_EXPOSURE_TAGS_CATEGORY = "no usable EXIF exposure tags"
MISSING_EXPOSURE_TAGS_SUMMARY_TEMPLATE = (
    "Source Images with {category}: {count}; each keeps a 0 EV shift"
)
NO_USABLE_EXPOSURE_TAGS_WARNING = (
    "no Source Image has a usable EXIF ExposureTime/FNumber/ISO triplet; "
    "Exposure Normalization falls back to 0 EV shifts"
)


def compute_ev100(exposure_time_seconds: float, f_number: float, iso_speed: float) -> float:
    """Return the ISO-100-normalized physical exposure value of one capture.

    Args:
        exposure_time_seconds: EXIF `ExposureTime` in seconds, strictly positive.
        f_number: EXIF `FNumber` focal ratio, strictly positive.
        iso_speed: EXIF `ISO`, strictly positive.

    Returns:
        `log2(N^2 / t) - log2(ISO / 100)` in stops.

    Raises:
        ValueError: If any parameter is not strictly positive.
    """
    if not (exposure_time_seconds > 0.0 and f_number > 0.0 and iso_speed > 0.0):
        raise ValueError(
            "exposure time, f-number, and ISO must all be strictly positive, received "
            f"t={exposure_time_seconds}, N={f_number}, ISO={iso_speed}"
        )
    aperture_term = math.log2(f_number**2 / exposure_time_seconds)
    iso_term = math.log2(iso_speed / ISO_REFERENCE_SPEED)
    return aperture_term - iso_term


def compute_exposure_plan(
    sorted_records: collections.abc.Sequence[SourceImageRecord],
    *,
    normalize_exposure: bool,
    max_ev_shift: float,
) -> ExposurePlan:
    """Return the Reference Exposure and per-frame normalization factors.

    Args:
        sorted_records: Source Images in chronological order.
        normalize_exposure: Whether Exposure Normalization is enabled.
        max_ev_shift: Symmetric clamp ceiling, in EV stops, applied to every shift.

    Returns:
        One shift and gain per record, in record order, in every mode.
    """
    if not normalize_exposure:
        return _build_disabled_plan(len(sorted_records))
    assumed_fixed_aperture = _resolve_fixed_aperture(sorted_records)
    ev100_values = _compute_ev100_values(sorted_records, assumed_fixed_aperture)
    reference_ev = _compute_reference_exposure(ev100_values)
    if reference_ev is None:
        logger.warning(NO_USABLE_EXPOSURE_TAGS_WARNING)
    return _build_enabled_plan(
        sorted_records,
        ev100_values,
        reference_ev,
        max_ev_shift,
        assumed_fixed_aperture,
    )


def _usable_positive_value(value: float | None) -> float | None:
    """Return the value when it is finite and strictly positive, otherwise None."""
    if value is None or not math.isfinite(value) or value <= 0.0:
        return None
    return value


def _resolve_fixed_aperture(records: collections.abc.Sequence[SourceImageRecord]) -> bool:
    """Return whether a sequence-wide absent FNumber is substituted uniformly."""
    has_reported_aperture = any(
        _usable_positive_value(record.exposure_tags.f_number) is not None for record in records
    )
    has_shutter_and_iso = any(
        _usable_positive_value(record.exposure_tags.exposure_time_seconds) is not None
        and _usable_positive_value(record.exposure_tags.iso_speed) is not None
        for record in records
    )
    return not has_reported_aperture and has_shutter_and_iso


def _compute_ev100_values(
    records: collections.abc.Sequence[SourceImageRecord],
    assumed_fixed_aperture: bool,
) -> list[float | None]:
    """Return each record's EV_100, or None when a usable tag is missing."""
    ev100_values: list[float | None] = []
    for record in records:
        exposure_tags = record.exposure_tags
        exposure_time_seconds = _usable_positive_value(exposure_tags.exposure_time_seconds)
        iso_speed = _usable_positive_value(exposure_tags.iso_speed)
        f_number = _usable_positive_value(exposure_tags.f_number)
        if f_number is None and assumed_fixed_aperture:
            f_number = FIXED_APERTURE_F_NUMBER
        if exposure_time_seconds is None or f_number is None or iso_speed is None:
            ev100_values.append(None)
            continue
        ev100_values.append(compute_ev100(exposure_time_seconds, f_number, iso_speed))
    return ev100_values


def _compute_reference_exposure(
    ev100_values: collections.abc.Sequence[float | None],
) -> float | None:
    """Return the P90 (linear interpolation) of the usable EV_100 values."""
    usable_values: list[float] = [value for value in ev100_values if value is not None]
    if not usable_values:
        return None
    # ADR-0001 anchoring rule: the Reference Exposure is the 90th percentile of
    # the valid EV_100 values, interpolated linearly between adjacent samples.
    return float(numpy.percentile(usable_values, REFERENCE_EXPOSURE_PERCENTILE, method="linear"))


def _clamp_ev_shift(raw_shift: float, max_ev_shift: float) -> float:
    """Clamp one frame's raw EV shift into the symmetric `[-max, +max]` band."""
    clamped_shift = min(max(raw_shift, -max_ev_shift), max_ev_shift)
    # A negative zero would report an unshifted frame as a `-0.0` stop shift, so
    # collapse both signed zeros onto the plain `0.0` identity shift.
    if clamped_shift == 0.0:
        return IDENTITY_EV_SHIFT
    return clamped_shift


def _build_disabled_plan(record_count: int) -> ExposurePlan:
    """Return the identity plan of a run with Exposure Normalization disabled."""
    return ExposurePlan(
        enabled=False,
        reference_exposure_ev=None,
        frame_ev_shifts=(IDENTITY_EV_SHIFT,) * record_count,
        frame_gains=(IDENTITY_GAIN,) * record_count,
        missing_exposure_count=0,
        clamped_frame_count=0,
        assumed_fixed_aperture=False,
    )


def _build_enabled_plan(
    records: collections.abc.Sequence[SourceImageRecord],
    ev100_values: collections.abc.Sequence[float | None],
    reference_ev: float | None,
    max_ev_shift: float,
    assumed_fixed_aperture: bool,
) -> ExposurePlan:
    """Shift every usable frame toward the Reference Exposure and collect the rest."""
    aggregator = CategoryWarningAggregator(logger)
    frame_ev_shifts: list[float] = []
    frame_gains: list[float] = []
    clamped_frame_count = 0
    for record, ev100 in zip(records, ev100_values, strict=True):
        if ev100 is None or reference_ev is None:
            aggregator.record_item(MISSING_EXPOSURE_TAGS_CATEGORY, record.relative_posix_path)
            frame_ev_shifts.append(IDENTITY_EV_SHIFT)
            frame_gains.append(IDENTITY_GAIN)
            continue
        raw_shift = ev100 - reference_ev
        clamped_shift = _clamp_ev_shift(raw_shift, max_ev_shift)
        if clamped_shift != raw_shift:
            clamped_frame_count += 1
        frame_ev_shifts.append(clamped_shift)
        frame_gains.append(GAIN_BASE**clamped_shift)
    aggregator.emit_summaries(_format_missing_exposure_summary)
    return ExposurePlan(
        enabled=True,
        reference_exposure_ev=reference_ev,
        frame_ev_shifts=tuple(frame_ev_shifts),
        frame_gains=tuple(frame_gains),
        missing_exposure_count=aggregator.count_for(MISSING_EXPOSURE_TAGS_CATEGORY),
        clamped_frame_count=clamped_frame_count,
        assumed_fixed_aperture=assumed_fixed_aperture,
    )


def _format_missing_exposure_summary(category: str, count: int) -> str:
    """Render the aggregated Pass-1 missing-tag WARNING for one category count."""
    return MISSING_EXPOSURE_TAGS_SUMMARY_TEMPLATE.format(category=category, count=count)
