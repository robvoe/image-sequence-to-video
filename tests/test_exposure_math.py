"""Verify EXIF linear-light EV exposure math and the sequence Exposure Plan."""

import datetime
import logging
import math
import pathlib

import pytest

from i2v._exposure_math import _clamp_ev_shift, compute_ev100, compute_exposure_plan
from i2v._models import (
    ExifExposureTags,
    ExposurePlan,
    FrameDimensions,
    SourceImageRecord,
)


def messages_at_level(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    """Return the formatted messages of every captured record at one log level."""
    return [record.getMessage() for record in caplog.records if record.levelno == level]


@pytest.mark.parametrize(
    ("exposure_time_seconds", "f_number", "iso_speed", "expected_ev100"),
    [
        pytest.param(1 / 125, 8.0, 100.0, 12.965784284662087, id="bright-daylight"),
        pytest.param(1 / 60, 2.8, 400.0, 6.877744249949002, id="overcast-late-afternoon"),
        pytest.param(30.0, 1.8, 3200.0, -8.210896782498619, id="night-long-exposure"),
        pytest.param(1 / 8000, 16.0, 100.0, 20.96578428466209, id="extreme-sunlit-snow"),
        pytest.param(60.0, 1.4, 25600.0, -12.936036941268036, id="extreme-starfield"),
        pytest.param(0.25, 2.0, 100.0, 4.0, id="exact-power-of-two"),
    ],
)
def test_compute_ev100_returns_iso_100_normalized_stops(
    exposure_time_seconds: float,
    f_number: float,
    iso_speed: float,
    expected_ev100: float,
) -> None:
    exposure_value = compute_ev100(exposure_time_seconds, f_number, iso_speed)

    assert exposure_value == pytest.approx(expected_ev100, abs=1e-9)


@pytest.mark.parametrize(
    ("exposure_time_seconds", "f_number", "iso_speed"),
    [
        pytest.param(0.0, 8.0, 100.0, id="zero-shutter"),
        pytest.param(1 / 125, 0.0, 100.0, id="zero-aperture"),
        pytest.param(1 / 125, 8.0, 0.0, id="zero-iso"),
        pytest.param(-1.0, 8.0, 100.0, id="negative-shutter"),
    ],
)
def test_compute_ev100_rejects_non_positive_parameters(
    exposure_time_seconds: float,
    f_number: float,
    iso_speed: float,
) -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        compute_ev100(exposure_time_seconds, f_number, iso_speed)


def test_homogeneous_sequence_yields_identity_gains() -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/0900.jpg"),
            relative_posix_path="0900.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 250,
                f_number=8.0,
                iso_speed=200.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0910.jpg"),
            relative_posix_path="0910.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 250,
                f_number=8.0,
                iso_speed=200.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0920.jpg"),
            relative_posix_path="0920.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 20),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 250,
                f_number=8.0,
                iso_speed=200.0,
            ),
        ),
    )

    plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.enabled is True
    assert plan.reference_exposure_ev == pytest.approx(12.965784284662087, abs=1e-9)
    assert plan.frame_ev_shifts == (0.0, 0.0, 0.0)
    assert plan.frame_gains == (1.0, 1.0, 1.0)
    assert plan.missing_exposure_count == 0
    assert plan.clamped_frame_count == 0
    assert plan.assumed_fixed_aperture is False
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 3


def test_reference_exposure_anchors_at_p90() -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/spread-05.jpg"),
            relative_posix_path="spread-05.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=2.0,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/spread-06.jpg"),
            relative_posix_path="spread-06.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 7, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1.0,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/spread-07.jpg"),
            relative_posix_path="spread-07.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.5,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/spread-08.jpg"),
            relative_posix_path="spread-08.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.25,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
    )

    plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.reference_exposure_ev == pytest.approx(7.7, abs=1e-12)
    assert plan.frame_ev_shifts == pytest.approx((-2.7, -1.7, -0.7, 0.3), abs=1e-12)
    assert plan.frame_gains == pytest.approx(
        (0.1538930516681145, 0.307786103336229, 0.615572206672458, 1.231144413344916),
        rel=1e-12,
    )
    assert plan.missing_exposure_count == 0
    assert plan.clamped_frame_count == 0
    assert plan.assumed_fixed_aperture is False
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 4


def test_ev_shifts_clamp_symmetrically() -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/level-1.jpg"),
            relative_posix_path="level-1.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/level-2.jpg"),
            relative_posix_path="level-2.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/level-3.jpg"),
            relative_posix_path="level-3.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 20),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/level-4.jpg"),
            relative_posix_path="level-4.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 30),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/level-5.jpg"),
            relative_posix_path="level-5.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 40),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/level-6.jpg"),
            relative_posix_path="level-6.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 50),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/level-7.jpg"),
            relative_posix_path="level-7.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 10, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/level-8.jpg"),
            relative_posix_path="level-8.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 10, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/level-9.jpg"),
            relative_posix_path="level-9.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 10, 20),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/plus-six.jpg"),
            relative_posix_path="plus-six.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 10, 30),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0009765625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/minus-six.jpg"),
            relative_posix_path="minus-six.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 10, 40),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=4.0,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
    )

    plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.reference_exposure_ev == pytest.approx(10.0, abs=1e-12)
    assert plan.frame_ev_shifts == pytest.approx(
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, -4.0),
        abs=1e-12,
    )
    assert plan.frame_gains == pytest.approx(
        (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 16.0, 0.0625),
        rel=1e-12,
    )
    assert plan.missing_exposure_count == 0
    assert plan.clamped_frame_count == 2
    assert plan.assumed_fixed_aperture is False
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 11


@pytest.mark.parametrize(
    ("records", "expected_reference_ev", "expected_frame_ev_shifts", "expected_frame_gains"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/lower-bound.jpg"),
                    relative_posix_path="lower-bound.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 11, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1.0,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/anchor-a.jpg"),
                    relative_posix_path="anchor-a.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 11, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.0625,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/anchor-b.jpg"),
                    relative_posix_path="anchor-b.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 11, 20),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.0625,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            10.0,
            (-4.0, 0.0, 0.0),
            (0.0625, 1.0, 1.0),
            id="lower-bound-minus-four",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/upper-09b.jpg"),
                    relative_posix_path="upper-09b.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 5, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/upper-06.jpg"),
                    relative_posix_path="upper-06.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1.0,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/upper-07.jpg"),
                    relative_posix_path="upper-07.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.5,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/upper-08.jpg"),
                    relative_posix_path="upper-08.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 7, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.25,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/upper-09.jpg"),
                    relative_posix_path="upper-09.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 7, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/anchor-a.jpg"),
                    relative_posix_path="anchor-a.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.0625,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/anchor-b.jpg"),
                    relative_posix_path="anchor-b.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 10),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.0625,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/anchor-c.jpg"),
                    relative_posix_path="anchor-c.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 20),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.0625,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/anchor-d.jpg"),
                    relative_posix_path="anchor-d.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 8, 30),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.0625,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/upper-10.jpg"),
                    relative_posix_path="upper-10.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.0625,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/upper-14.jpg"),
                    relative_posix_path="upper-14.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 10, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 256,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            10.0,
            (-1.0, -4.0, -3.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0),
            (0.5, 0.0625, 0.125, 0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 16.0),
            id="upper-bound-plus-four",
        ),
    ],
)
def test_ev_shift_exactly_at_clamp_bound_is_not_counted(
    records: tuple[SourceImageRecord, ...],
    expected_reference_ev: float,
    expected_frame_ev_shifts: tuple[float, ...],
    expected_frame_gains: tuple[float, ...],
) -> None:
    plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.reference_exposure_ev == pytest.approx(expected_reference_ev, abs=1e-12)
    assert plan.frame_ev_shifts == pytest.approx(expected_frame_ev_shifts, abs=1e-12)
    assert plan.frame_gains == pytest.approx(expected_frame_gains, rel=1e-12)
    assert plan.missing_exposure_count == 0
    assert plan.clamped_frame_count == 0
    assert plan.assumed_fixed_aperture is False
    assert (
        len(plan.frame_ev_shifts)
        == len(plan.frame_gains)
        == len(records)
        == len(expected_frame_ev_shifts)
    )


def test_zero_shift_is_a_positive_zero_with_unit_gain() -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/steady-a.jpg"),
            relative_posix_path="steady-a.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 14, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 250,
                f_number=8.0,
                iso_speed=200.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/steady-b.jpg"),
            relative_posix_path="steady-b.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 14, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 250,
                f_number=8.0,
                iso_speed=200.0,
            ),
        ),
    )

    plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.frame_ev_shifts == (0.0, 0.0)
    assert [math.copysign(1.0, shift) for shift in plan.frame_ev_shifts] == [1.0, 1.0]
    assert plan.frame_gains == (1.0, 1.0)
    assert plan.clamped_frame_count == 0
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 2

    clamped_negative_zero = _clamp_ev_shift(-0.0, 4.0)

    assert clamped_negative_zero == 0.0
    assert math.copysign(1.0, clamped_negative_zero) == 1.0


def test_zero_max_ev_shift_flattens_every_gain() -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/noon.jpg"),
            relative_posix_path="noon.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=0.0625,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/midnight.jpg"),
            relative_posix_path="midnight.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 12, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=4.0,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
    )

    plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=0.0)

    assert plan.reference_exposure_ev == pytest.approx(9.4, abs=1e-12)
    assert plan.frame_ev_shifts == (0.0, 0.0)
    assert plan.frame_gains == (1.0, 1.0)
    assert plan.missing_exposure_count == 0
    assert plan.clamped_frame_count == 2
    assert plan.assumed_fixed_aperture is False
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 2


def test_fixed_aperture_substitution_keeps_relative_shifts_exact() -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/fixed-1.jpg"),
            relative_posix_path="fixed-1.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 13, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 125,
                f_number=None,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/fixed-2.jpg"),
            relative_posix_path="fixed-2.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 13, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 500,
                f_number=None,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/fixed-3.jpg"),
            relative_posix_path="fixed-3.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 13, 20),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 500,
                f_number=None,
                iso_speed=400.0,
            ),
        ),
    )

    plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.assumed_fixed_aperture is True
    assert plan.reference_exposure_ev == pytest.approx(8.565784284662087, abs=1e-9)
    assert plan.frame_ev_shifts == pytest.approx((-1.6, 0.4, -1.6), abs=1e-9)
    assert plan.frame_gains == pytest.approx(
        (0.32987697769322366, 1.3195079107728946, 0.32987697769322366),
        rel=1e-12,
    )
    assert plan.missing_exposure_count == 0
    assert plan.clamped_frame_count == 0
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 3


@pytest.mark.parametrize(
    ("records", "expected_missing_path_fragment"),
    [
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-untagged.jpg"),
                    relative_posix_path="noon-untagged.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=None,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-untagged.jpg",
            id="missing-iso",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-no-shutter.jpg"),
                    relative_posix_path="noon-no-shutter.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=None,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-no-shutter.jpg",
            id="missing-shutter",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-partial-aperture.jpg"),
                    relative_posix_path="noon-partial-aperture.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=None,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-partial-aperture.jpg",
            id="partial-missing-aperture-is-not-a-substitution",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-zero-shutter.jpg"),
                    relative_posix_path="noon-zero-shutter.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=0.0,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-zero-shutter.jpg",
            id="non-positive-shutter-is-unusable",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-nan-shutter.jpg"),
                    relative_posix_path="noon-nan-shutter.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=float("nan"),
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-nan-shutter.jpg",
            id="nan-shutter",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-infinite-shutter.jpg"),
                    relative_posix_path="noon-infinite-shutter.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=float("inf"),
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-infinite-shutter.jpg",
            id="inf-shutter",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-negative-infinite-shutter.jpg"),
                    relative_posix_path="noon-negative-infinite-shutter.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=float("-inf"),
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-negative-infinite-shutter.jpg",
            id="negative-inf-shutter",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-nan-aperture.jpg"),
                    relative_posix_path="noon-nan-aperture.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=float("nan"),
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-nan-aperture.jpg",
            id="nan-aperture",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-infinite-aperture.jpg"),
                    relative_posix_path="noon-infinite-aperture.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=float("inf"),
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-infinite-aperture.jpg",
            id="inf-aperture",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-negative-infinite-aperture.jpg"),
                    relative_posix_path="noon-negative-infinite-aperture.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=float("-inf"),
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-negative-infinite-aperture.jpg",
            id="negative-inf-aperture",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-nan-iso.jpg"),
                    relative_posix_path="noon-nan-iso.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=float("nan"),
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-nan-iso.jpg",
            id="nan-iso",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-infinite-iso.jpg"),
                    relative_posix_path="noon-infinite-iso.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=float("inf"),
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-infinite-iso.jpg",
            id="inf-iso",
        ),
        pytest.param(
            (
                SourceImageRecord(
                    path=pathlib.Path("/photos/dawn.jpg"),
                    relative_posix_path="dawn.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/noon-negative-infinite-iso.jpg"),
                    relative_posix_path="noon-negative-infinite-iso.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 125,
                        f_number=8.0,
                        iso_speed=float("-inf"),
                    ),
                ),
                SourceImageRecord(
                    path=pathlib.Path("/photos/dusk.jpg"),
                    relative_posix_path="dusk.jpg",
                    capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
                    oriented_dimensions=FrameDimensions(width=6000, height=4000),
                    exposure_tags=ExifExposureTags(
                        exposure_time_seconds=1 / 60,
                        f_number=8.0,
                        iso_speed=100.0,
                    ),
                ),
            ),
            "noon-negative-infinite-iso.jpg",
            id="negative-inf-iso",
        ),
    ],
)
def test_unusable_exposure_tags_zero_the_single_frame(
    records: tuple[SourceImageRecord, ...],
    expected_missing_path_fragment: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG, logger="i2v._exposure_math"):
        plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.reference_exposure_ev == pytest.approx(12.85989491575673, abs=1e-9)
    assert plan.frame_ev_shifts == pytest.approx(
        (0.10588936890535727, 0.0, -0.9530043201482119), abs=1e-9
    )
    assert plan.frame_gains == pytest.approx(
        (1.0761575979471107, 1.0, 0.5165556470146129),
        rel=1e-12,
    )
    assert plan.missing_exposure_count == 1
    assert plan.clamped_frame_count == 0
    assert plan.assumed_fixed_aperture is False
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 3

    assert messages_at_level(caplog, logging.DEBUG) == [
        f"no usable EXIF exposure tags: {expected_missing_path_fragment}"
    ]
    assert messages_at_level(caplog, logging.WARNING) == [
        "Source Images with no usable EXIF exposure tags: 1; each keeps a 0 EV shift"
    ]
    assert "/photos" not in caplog.text


def test_zero_usable_tags_degrade_to_identity(caplog: pytest.LogCaptureFixture) -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/untagged-a.jpg"),
            relative_posix_path="untagged-a.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 7, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/untagged-b.jpg"),
            relative_posix_path="untagged-b.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 7, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 125,
                f_number=None,
                iso_speed=None,
            ),
        ),
    )

    with caplog.at_level(logging.DEBUG, logger="i2v._exposure_math"):
        plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.enabled is True
    assert plan.reference_exposure_ev is None
    assert plan.frame_ev_shifts == (0.0, 0.0)
    assert plan.frame_gains == (1.0, 1.0)
    assert plan.missing_exposure_count == 2
    assert plan.clamped_frame_count == 0
    assert plan.assumed_fixed_aperture is False
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 2
    assert messages_at_level(caplog, logging.DEBUG) == [
        "no usable EXIF exposure tags: untagged-a.jpg",
        "no usable EXIF exposure tags: untagged-b.jpg",
    ]
    assert messages_at_level(caplog, logging.WARNING) == [
        "no Source Image has a usable EXIF ExposureTime/FNumber/ISO triplet; "
        "Exposure Normalization falls back to 0 EV shifts",
        "Source Images with no usable EXIF exposure tags: 2; each keeps a 0 EV shift",
    ]
    assert "/photos" not in caplog.text


def test_missing_exposure_tags_report_each_relative_path_at_debug_and_one_counted_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/0600-dawn.jpg"),
            relative_posix_path="0600-dawn.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 30,
                f_number=4.0,
                iso_speed=800.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0700-missing-tags.jpg"),
            relative_posix_path="0700-missing-tags.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 7, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0800-morning.jpg"),
            relative_posix_path="0800-morning.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 8, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 250,
                f_number=8.0,
                iso_speed=200.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0900-missing-tags.jpg"),
            relative_posix_path="0900-missing-tags.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1000-late-morning.jpg"),
            relative_posix_path="1000-late-morning.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 10, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 500,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1100-near-noon.jpg"),
            relative_posix_path="1100-near-noon.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 11, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 500,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1200-noon.jpg"),
            relative_posix_path="1200-noon.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 12, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 500,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1300-missing-tags.jpg"),
            relative_posix_path="1300-missing-tags.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 13, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1400-afternoon.jpg"),
            relative_posix_path="1400-afternoon.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 14, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 500,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1800-missing-tags.jpg"),
            relative_posix_path="1800-missing-tags.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 18, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
    )

    with caplog.at_level(logging.DEBUG, logger="i2v._exposure_math"):
        plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.missing_exposure_count == 4
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 10
    assert [plan.frame_ev_shifts[index] for index in (1, 3, 7, 9)] == [0.0, 0.0, 0.0, 0.0]
    assert [plan.frame_gains[index] for index in (1, 3, 7, 9)] == [1.0, 1.0, 1.0, 1.0]
    assert messages_at_level(caplog, logging.DEBUG) == [
        "no usable EXIF exposure tags: 0700-missing-tags.jpg",
        "no usable EXIF exposure tags: 0900-missing-tags.jpg",
        "no usable EXIF exposure tags: 1300-missing-tags.jpg",
        "no usable EXIF exposure tags: 1800-missing-tags.jpg",
    ]
    assert messages_at_level(caplog, logging.WARNING) == [
        "Source Images with no usable EXIF exposure tags: 4; each keeps a 0 EV shift"
    ]
    assert "/photos" not in caplog.text


def test_ten_fully_untagged_images_report_one_debug_line_each_and_two_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/0001-untagged.jpg"),
            relative_posix_path="0001-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 6, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0002-untagged.jpg"),
            relative_posix_path="0002-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 6, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0003-untagged.jpg"),
            relative_posix_path="0003-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 6, 20),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0004-untagged.jpg"),
            relative_posix_path="0004-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 6, 30),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0005-untagged.jpg"),
            relative_posix_path="0005-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 6, 40),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0006-untagged.jpg"),
            relative_posix_path="0006-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 6, 50),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0007-untagged.jpg"),
            relative_posix_path="0007-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 7, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0008-untagged.jpg"),
            relative_posix_path="0008-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 7, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0009-untagged.jpg"),
            relative_posix_path="0009-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 7, 20),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0010-untagged.jpg"),
            relative_posix_path="0010-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 7, 30),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
    )

    with caplog.at_level(logging.DEBUG, logger="i2v._exposure_math"):
        plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.reference_exposure_ev is None
    assert plan.missing_exposure_count == 10
    assert plan.frame_ev_shifts == (0.0,) * 10
    assert plan.frame_gains == (1.0,) * 10
    assert messages_at_level(caplog, logging.DEBUG) == [
        "no usable EXIF exposure tags: 0001-untagged.jpg",
        "no usable EXIF exposure tags: 0002-untagged.jpg",
        "no usable EXIF exposure tags: 0003-untagged.jpg",
        "no usable EXIF exposure tags: 0004-untagged.jpg",
        "no usable EXIF exposure tags: 0005-untagged.jpg",
        "no usable EXIF exposure tags: 0006-untagged.jpg",
        "no usable EXIF exposure tags: 0007-untagged.jpg",
        "no usable EXIF exposure tags: 0008-untagged.jpg",
        "no usable EXIF exposure tags: 0009-untagged.jpg",
        "no usable EXIF exposure tags: 0010-untagged.jpg",
    ]
    assert messages_at_level(caplog, logging.WARNING) == [
        "no Source Image has a usable EXIF ExposureTime/FNumber/ISO triplet; "
        "Exposure Normalization falls back to 0 EV shifts",
        "Source Images with no usable EXIF exposure tags: 10; each keeps a 0 EV shift",
    ]
    assert "/photos" not in caplog.text


@pytest.mark.parametrize(
    "untagged_count",
    [pytest.param(3, id="three-images"), pytest.param(50, id="fifty-images")],
)
def test_warning_count_stays_constant_as_the_sequence_length_grows(
    untagged_count: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    records = tuple(
        SourceImageRecord(
            path=pathlib.Path(f"/photos/{index:04d}-untagged.jpg"),
            relative_posix_path=f"{index:04d}-untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 6, 0)
            + datetime.timedelta(minutes=index),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        )
        for index in range(untagged_count)
    )

    with caplog.at_level(logging.DEBUG, logger="i2v._exposure_math"):
        plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.missing_exposure_count == untagged_count
    assert len(messages_at_level(caplog, logging.DEBUG)) == untagged_count
    assert len(messages_at_level(caplog, logging.WARNING)) == 2
    assert "/photos" not in caplog.text


def test_disabled_normalization_returns_identity_plan(caplog: pytest.LogCaptureFixture) -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/night.jpg"),
            relative_posix_path="night.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 22, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=30.0,
                f_number=1.8,
                iso_speed=3200.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/untagged.jpg"),
            relative_posix_path="untagged.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 22, 10),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
        ),
    )

    with caplog.at_level(logging.WARNING):
        plan = compute_exposure_plan(records, normalize_exposure=False, max_ev_shift=4.0)

    assert plan == ExposurePlan(
        enabled=False,
        reference_exposure_ev=None,
        frame_ev_shifts=(0.0, 0.0),
        frame_gains=(1.0, 1.0),
        missing_exposure_count=0,
        clamped_frame_count=0,
        assumed_fixed_aperture=False,
    )
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 2
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []


def test_realistic_dawn_to_night_sequence_shifts_toward_the_anchor() -> None:
    records = (
        SourceImageRecord(
            path=pathlib.Path("/photos/0530-pre-dawn.jpg"),
            relative_posix_path="0530-pre-dawn.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 5, 30),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=2.0,
                f_number=2.8,
                iso_speed=3200.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0700-dawn.jpg"),
            relative_posix_path="0700-dawn.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 7, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 30,
                f_number=4.0,
                iso_speed=800.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/0930-morning.jpg"),
            relative_posix_path="0930-morning.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 9, 30),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 500,
                f_number=8.0,
                iso_speed=200.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1230-noon.jpg"),
            relative_posix_path="1230-noon.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 12, 30),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 500,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1330-early-afternoon.jpg"),
            relative_posix_path="1330-early-afternoon.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 13, 30),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 500,
                f_number=8.0,
                iso_speed=100.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1600-afternoon.jpg"),
            relative_posix_path="1600-afternoon.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 16, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 250,
                f_number=8.0,
                iso_speed=400.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/1900-dusk.jpg"),
            relative_posix_path="1900-dusk.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 19, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=1 / 8,
                f_number=2.8,
                iso_speed=1600.0,
            ),
        ),
        SourceImageRecord(
            path=pathlib.Path("/photos/2100-night.jpg"),
            relative_posix_path="2100-night.jpg",
            capture_local_time=datetime.datetime(2024, 5, 1, 21, 0),
            oriented_dimensions=FrameDimensions(width=6000, height=4000),
            exposure_tags=ExifExposureTags(
                exposure_time_seconds=4.0,
                f_number=2.8,
                iso_speed=6400.0,
            ),
        ),
    )

    plan = compute_exposure_plan(records, normalize_exposure=True, max_ev_shift=4.0)

    assert plan.reference_exposure_ev == pytest.approx(14.965784284662087, abs=1e-9)
    assert plan.frame_ev_shifts == pytest.approx(
        (-4.0, -4.0, -1.0, 0.0, 0.0, -3.0, -4.0, -4.0), abs=1e-9
    )
    assert plan.frame_gains == pytest.approx(
        (0.0625, 0.0625, 0.5, 1.0, 1.0, 0.125, 0.0625, 0.0625),
        rel=1e-12,
    )
    assert plan.frame_ev_shifts[3] == 0.0
    assert plan.frame_ev_shifts[4] == 0.0
    assert plan.frame_gains[7] < 1.0
    assert plan.missing_exposure_count == 0
    assert plan.clamped_frame_count == 4
    assert plan.assumed_fixed_aperture is False
    assert len(plan.frame_ev_shifts) == len(plan.frame_gains) == len(records) == 8
