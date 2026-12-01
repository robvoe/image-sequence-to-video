"""Verify Capture Window parsing, the active weekly schedule, and active-time integration."""

import dataclasses
import datetime
import pathlib

import pytest

from i2v._errors import CliValidationError
from i2v._models import (
    MINUTES_PER_DAY,
    CaptureWindowRule,
    FrameDimensions,
    GapMode,
    SourceImageRecord,
    WindowConfig,
)
from i2v._timeline import analyze_cadence_and_gaps
from i2v._windows import (
    MINUTES_PER_WEEK,
    WeeklySchedule,
    build_weekly_schedule,
    integrate_active_schedule,
    is_local_time_retained,
    parse_capture_window_rule,
)

# 2024-05-06 is a Monday, 2024-05-11 a Saturday, 2024-05-12 a Sunday, and
# 2024-05-13 the following Monday.
#
# Weekly 08:00-18:00 take-window schedule: one interval per weekday.
DAILY_0800_1800_INTERVALS = (
    (480, 1080),
    (1920, 2520),
    (3360, 3960),
    (4800, 5400),
    (6240, 6840),
    (7680, 8280),
    (9120, 9720),
)
# Weekly `take-sun 22:00-06:00` schedule: Sunday evening plus the Monday dawn it owns.
SUNDAY_2200_0600_INTERVALS = ((0, 360), (9960, 10080))
# A Monday-first week starts Sunday at minute 8640, so the 2024 European
# daylight-saving transitions at Sunday 02:00 lie at 8760 and the cases below pin
# their Sunday-only windows at 8640 + the local time of day.


@pytest.mark.parametrize(
    (
        "raw_expression",
        "expected_weekdays",
        "expected_start_minute",
        "expected_end_minute",
        "expected_canonical_expression",
    ),
    [
        pytest.param("mon", frozenset({0}), 0, 1440, "mon", id="single-weekday"),
        pytest.param("tue-thu", frozenset({1, 2, 3}), 0, 1440, "tue-thu", id="midweek-range"),
        pytest.param(
            "MON-FRI", frozenset({0, 1, 2, 3, 4}), 0, 1440, "mon-fri", id="uppercase-range"
        ),
        pytest.param("sat-sun", frozenset({5, 6}), 0, 1440, "sat-sun", id="weekend-range"),
        pytest.param(
            "fri-mon",
            frozenset({4, 5, 6, 0}),
            0,
            1440,
            "fri-mon",
            id="week-boundary-range",
        ),
        pytest.param("sun-mon", frozenset({6, 0}), 0, 1440, "sun-mon", id="two-day-week-boundary"),
        pytest.param(
            "mon,wed,fri",
            frozenset({0, 2, 4}),
            0,
            1440,
            "mon,wed,fri",
            id="comma-separated-days",
        ),
        pytest.param(
            "mon-thu,sat",
            frozenset({0, 1, 2, 3, 5}),
            0,
            1440,
            "mon-thu,sat",
            id="range-with-single-day",
        ),
        pytest.param(
            "wed,thu,fri,mon,tue",
            frozenset({0, 1, 2, 3, 4}),
            0,
            1440,
            "mon-fri",
            id="unsorted-days-normalize-to-a-range",
        ),
        pytest.param(
            "fri-sun,mon",
            frozenset({4, 5, 6, 0}),
            0,
            1440,
            "fri-mon",
            id="week-boundary-runs-merge",
        ),
        pytest.param("mon-mon", frozenset({0}), 0, 1440, "mon", id="degenerate-single-day-range"),
        pytest.param(
            "mon-sun",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            0,
            1440,
            "00:00-24:00",
            id="full-week-drops-to-the-time-component",
        ),
        pytest.param(
            "08:00-18:00",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            480,
            1080,
            "08:00-18:00",
            id="time-only",
        ),
        pytest.param(
            "00:00-24:00",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            0,
            1440,
            "00:00-24:00",
            id="full-day-time-only",
        ),
        pytest.param(
            "23:59-24:00",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            1439,
            1440,
            "23:59-24:00",
            id="last-minute-of-day",
        ),
        pytest.param(
            "23:59-00:00",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            1439,
            1440,
            "23:59-24:00",
            id="midnight-end-normalizes-to-end-of-day",
        ),
        pytest.param(
            "22:00-00:00",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            1320,
            1440,
            "22:00-24:00",
            id="midnight-terminated-time-only",
        ),
        pytest.param(
            "sun 22:00-00:00",
            frozenset({6}),
            1320,
            1440,
            "sun 22:00-24:00",
            id="midnight-terminated-sunday",
        ),
        pytest.param(
            "06:00-00:00",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            360,
            1440,
            "06:00-24:00",
            id="midnight-terminated-dawn-range",
        ),
        pytest.param(
            "00:01-00:00",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            1,
            1440,
            "00:01-24:00",
            id="midnight-terminated-minute-past-midnight",
        ),
        pytest.param(
            "mon 08:00-18:00", frozenset({0}), 480, 1080, "mon 08:00-18:00", id="weekday-and-time"
        ),
        pytest.param(
            "sun 22:00-06:00",
            frozenset({6}),
            1320,
            360,
            "sun 22:00-06:00",
            id="midnight-wrapping-time",
        ),
        pytest.param(
            "  Mon-Fri   08:00-18:00 ",
            frozenset({0, 1, 2, 3, 4}),
            480,
            1080,
            "mon-fri 08:00-18:00",
            id="surrounding-whitespace",
        ),
        pytest.param(
            "mon 00:00-24:00", frozenset({0}), 0, 1440, "mon", id="full-day-component-drops"
        ),
        pytest.param(
            "mon-sun 08:00-18:00",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            480,
            1080,
            "08:00-18:00",
            id="full-week-component-drops",
        ),
        pytest.param(
            "mon-sun 00:00-24:00",
            frozenset({0, 1, 2, 3, 4, 5, 6}),
            0,
            1440,
            "00:00-24:00",
            id="all-week-rule-keeps-the-time-component",
        ),
    ],
)
def test_parse_capture_window_rule_parses_weekdays_and_time_ranges(
    raw_expression: str,
    expected_weekdays: frozenset[int],
    expected_start_minute: int,
    expected_end_minute: int,
    expected_canonical_expression: str,
) -> None:
    rule = parse_capture_window_rule(raw_expression)

    assert rule.weekdays == expected_weekdays
    assert rule.start_minute == expected_start_minute
    assert rule.end_minute == expected_end_minute
    assert rule.canonical_expression == expected_canonical_expression


@pytest.mark.parametrize(
    "raw_expression",
    [
        pytest.param("MON-FRI", id="uppercase"),
        pytest.param("  mon   08:00-18:00  ", id="surrounding-whitespace"),
        pytest.param("sun 22:00-06:00", id="midnight-wrapping"),
    ],
)
def test_parse_capture_window_rule_preserves_the_raw_expression(raw_expression: str) -> None:
    rule = parse_capture_window_rule(raw_expression)

    assert rule.raw_expression == raw_expression


@pytest.mark.parametrize(
    "raw_expression",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="whitespace-only"),
        pytest.param("mo-fr", id="two-letter-weekday"),
        pytest.param("monday", id="full-weekday-name"),
        pytest.param("funday", id="unknown-weekday-name"),
        pytest.param("mon-", id="dangling-range-start"),
        pytest.param("-fri", id="dangling-range-end"),
        pytest.param("mon,,fri", id="empty-comma-component"),
        pytest.param("mon,fri,", id="trailing-comma"),
        pytest.param("mon-tue-wed", id="double-range"),
        pytest.param("24:00-06:00", id="end-of-day-as-range-start"),
        pytest.param("08:00-08:00", id="empty-time-range"),
        pytest.param("00:00-00:00", id="midnight-to-midnight-empty-range"),
        pytest.param("08:00-25:00", id="hour-past-end-of-day"),
        pytest.param("08:00-24:01", id="minute-past-end-of-day"),
        pytest.param("08:60-18:00", id="minute-out-of-range"),
        pytest.param("8:00-18:00", id="one-digit-hour"),
        pytest.param("08:00", id="time-without-a-range"),
        pytest.param("08:00-18:00 mon", id="time-before-weekdays"),
        pytest.param("mon fri", id="weekday-in-the-time-position"),
        pytest.param("mon 08:00-18:00 extra", id="three-components"),
        pytest.param("08:00-18:00,mon", id="day-list-appended-to-time"),
    ],
)
def test_parse_capture_window_rule_rejects_invalid_syntax(raw_expression: str) -> None:
    with pytest.raises(CliValidationError, match="invalid Capture Window expression") as error_info:
        parse_capture_window_rule(raw_expression)

    assert error_info.value.exit_code == 2


@pytest.mark.parametrize(
    "canonical_expression",
    [
        pytest.param("mon", id="single-weekday"),
        pytest.param("mon-fri", id="weekday-range"),
        pytest.param("fri-mon", id="week-boundary-range"),
        pytest.param("mon,wed,fri", id="comma-separated-days"),
        pytest.param("mon-thu,sat", id="range-with-single-day"),
        pytest.param("00:00-24:00", id="full-week"),
        pytest.param("08:00-18:00", id="time-only"),
        pytest.param("23:59-24:00", id="last-minute-of-day"),
        pytest.param("sun 22:00-06:00", id="midnight-wrapping-time"),
        pytest.param("mon-fri 08:00-18:00", id="weekday-and-time"),
    ],
)
def test_parse_capture_window_rule_canonical_expression_reparses_unchanged(
    canonical_expression: str,
) -> None:
    rule = parse_capture_window_rule(canonical_expression)

    assert rule.canonical_expression == canonical_expression
    assert rule.raw_expression == canonical_expression


@pytest.mark.parametrize(
    ("midnight_expression", "end_of_day_expression"),
    [
        pytest.param("22:00-00:00", "22:00-24:00", id="evening-to-midnight"),
        pytest.param("sun 22:00-00:00", "sun 22:00-24:00", id="sunday-evening-to-midnight"),
        pytest.param("06:00-00:00", "06:00-24:00", id="dawn-to-midnight"),
    ],
)
def test_parse_capture_window_rule_normalizes_a_midnight_end_to_end_of_day(
    midnight_expression: str,
    end_of_day_expression: str,
) -> None:
    midnight_rule = parse_capture_window_rule(midnight_expression)
    end_of_day_rule = parse_capture_window_rule(end_of_day_expression)

    assert midnight_rule.raw_expression == midnight_expression
    assert midnight_rule.weekdays == end_of_day_rule.weekdays
    assert midnight_rule.start_minute == end_of_day_rule.start_minute
    assert midnight_rule.end_minute == end_of_day_rule.end_minute
    assert midnight_rule.canonical_expression == end_of_day_rule.canonical_expression

    midnight_schedule = build_weekly_schedule(WindowConfig(take_rules=(midnight_rule,)))
    end_of_day_schedule = build_weekly_schedule(WindowConfig(take_rules=(end_of_day_rule,)))

    assert midnight_schedule.intervals == end_of_day_schedule.intervals
    assert midnight_schedule.active_minutes == end_of_day_schedule.active_minutes
    assert midnight_schedule.is_full_week is end_of_day_schedule.is_full_week
    for moment in (
        datetime.datetime(2024, 5, 6, 21, 59, 59, 999999),
        datetime.datetime(2024, 5, 6, 22, 0),
        datetime.datetime(2024, 5, 6, 23, 59, 59, 999999),
        datetime.datetime(2024, 5, 7, 0, 0),
        datetime.datetime(2024, 5, 12, 23, 0),
        datetime.datetime(2024, 5, 13, 0, 0),
    ):
        midnight_retained = is_local_time_retained(
            moment,
            WindowConfig(take_rules=(midnight_rule,)),
        )
        end_of_day_retained = is_local_time_retained(
            moment,
            WindowConfig(take_rules=(end_of_day_rule,)),
        )
        assert midnight_retained is end_of_day_retained


@pytest.mark.parametrize(
    ("intervals", "expected_active_minutes", "expected_is_full_week"),
    [
        pytest.param((), 0, False, id="empty-week"),
        pytest.param(((480, 720),), 240, False, id="single-morning-window"),
        pytest.param(((0, 1440),), 1440, False, id="single-full-day"),
        pytest.param(((0, 7200),), 7200, False, id="monday-to-friday"),
        pytest.param(SUNDAY_2200_0600_INTERVALS, 480, False, id="midnight-wrapping-window"),
        pytest.param(((0, 10080),), 10080, True, id="full-week"),
    ],
)
def test_weekly_schedule_reports_active_minutes_and_full_week(
    intervals: tuple[tuple[int, int], ...],
    expected_active_minutes: int,
    expected_is_full_week: bool,
) -> None:
    schedule = WeeklySchedule(intervals=intervals)

    assert schedule.active_minutes == expected_active_minutes
    assert schedule.is_full_week is expected_is_full_week


@pytest.mark.parametrize(
    "intervals",
    [
        pytest.param(((0, 10081),), id="past-the-end-of-the-week"),
        pytest.param(((480, 480),), id="empty-span"),
        pytest.param(((720, 480),), id="reversed-span"),
        pytest.param(((0, 60), (60, 120)), id="adjacent-spans-not-merged"),
        pytest.param(((480, 720), (600, 660)), id="overlapping-spans"),
        pytest.param(((720, 840), (480, 600)), id="unsorted-spans"),
    ],
)
def test_weekly_schedule_rejects_unnormalized_intervals(
    intervals: tuple[tuple[int, int], ...],
) -> None:
    with pytest.raises(ValueError, match="intervals must be"):
        WeeklySchedule(intervals=intervals)


def test_weekly_schedule_is_a_frozen_slotted_value_object() -> None:
    schedule = WeeklySchedule(intervals=((480, 720),))
    equivalent_schedule = WeeklySchedule(intervals=((480, 720),))

    assert dataclasses.is_dataclass(schedule)
    assert tuple(field.name for field in dataclasses.fields(WeeklySchedule)) == ("intervals",)
    assert not hasattr(schedule, "__dict__")
    assert schedule == equivalent_schedule
    assert hash(schedule) == hash(equivalent_schedule)
    assert {schedule: "morning"}[equivalent_schedule] == "morning"
    with pytest.raises(dataclasses.FrozenInstanceError):
        WeeklySchedule.__setattr__(schedule, "intervals", ())


@pytest.mark.parametrize(
    ("windows", "expected_intervals", "expected_active_minutes", "expected_is_full_week"),
    [
        pytest.param(WindowConfig(), ((0, 10080),), 10080, True, id="no-rules"),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon 08:00-12:00",
                        canonical_expression="mon 08:00-12:00",
                        weekdays=frozenset({0}),
                        start_minute=480,
                        end_minute=720,
                    ),
                )
            ),
            ((480, 720),),
            240,
            False,
            id="single-take-rule",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon 08:00-12:00",
                        canonical_expression="mon 08:00-12:00",
                        weekdays=frozenset({0}),
                        start_minute=480,
                        end_minute=720,
                    ),
                    CaptureWindowRule(
                        raw_expression="mon 10:00-14:00",
                        canonical_expression="mon 10:00-14:00",
                        weekdays=frozenset({0}),
                        start_minute=600,
                        end_minute=840,
                    ),
                )
            ),
            ((480, 840),),
            360,
            False,
            id="overlapping-take-rules-merge",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon 08:00-12:00",
                        canonical_expression="mon 08:00-12:00",
                        weekdays=frozenset({0}),
                        start_minute=480,
                        end_minute=720,
                    ),
                ),
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="mon 10:00-11:00",
                        canonical_expression="mon 10:00-11:00",
                        weekdays=frozenset({0}),
                        start_minute=600,
                        end_minute=660,
                    ),
                ),
            ),
            ((480, 600), (660, 720)),
            180,
            False,
            id="skip-rule-carves-the-take-rule",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="sun 22:00-06:00",
                        canonical_expression="sun 22:00-06:00",
                        weekdays=frozenset({6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            SUNDAY_2200_0600_INTERVALS,
            480,
            False,
            id="midnight-wrapping-take-rule",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="fri-mon 08:00-12:00",
                        canonical_expression="fri-mon 08:00-12:00",
                        weekdays=frozenset({4, 5, 6, 0}),
                        start_minute=480,
                        end_minute=720,
                    ),
                )
            ),
            ((480, 720), (6240, 6480), (7680, 7920), (9120, 9360)),
            960,
            False,
            id="week-boundary-weekday-range",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="00:00-24:00",
                        canonical_expression="00:00-24:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            ((0, 10080),),
            10080,
            True,
            id="full-day-take-rule-is-a-full-week",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon 22:00-24:00",
                        canonical_expression="mon 22:00-24:00",
                        weekdays=frozenset({0}),
                        start_minute=1320,
                        end_minute=1440,
                    ),
                    CaptureWindowRule(
                        raw_expression="tue 00:00-02:00",
                        canonical_expression="tue 00:00-02:00",
                        weekdays=frozenset({1}),
                        start_minute=0,
                        end_minute=120,
                    ),
                )
            ),
            ((1320, 1560),),
            240,
            False,
            id="touching-take-rules-merge-too",
        ),
        pytest.param(
            WindowConfig(
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="mon",
                        canonical_expression="mon",
                        weekdays=frozenset({0}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            ((1440, 10080),),
            8640,
            False,
            id="skip-only-minus-monday",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon 08:00-12:00",
                        canonical_expression="mon 08:00-12:00",
                        weekdays=frozenset({0}),
                        start_minute=480,
                        end_minute=720,
                    ),
                ),
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="tue 08:00-12:00",
                        canonical_expression="tue 08:00-12:00",
                        weekdays=frozenset({1}),
                        start_minute=480,
                        end_minute=720,
                    ),
                ),
            ),
            ((480, 720),),
            240,
            False,
            id="disjoint-skip-rule-leaves-the-take-rule",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon-fri",
                        canonical_expression="mon-fri",
                        weekdays=frozenset({0, 1, 2, 3, 4}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            ((0, 7200),),
            7200,
            False,
            id="weekday-only-take-rule",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="fri-mon 22:00-06:00",
                        canonical_expression="fri-mon 22:00-06:00",
                        weekdays=frozenset({4, 5, 6, 0}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            ((0, 360), (1320, 1800), (7080, 7560), (8520, 9000), (9960, 10080)),
            1920,
            False,
            id="week-boundary-range-of-midnight-wrapping-times",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon",
                        canonical_expression="mon",
                        weekdays=frozenset({0}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            ((0, 1440),),
            1440,
            False,
            id="single-full-day-weekday",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="22:00-00:00",
                        canonical_expression="22:00-24:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=1320,
                        end_minute=0,
                    ),
                )
            ),
            (
                (1320, 1440),
                (2760, 2880),
                (4200, 4320),
                (5640, 5760),
                (7080, 7200),
                (8520, 8640),
                (9960, 10080),
            ),
            840,
            False,
            id="midnight-terminated-daily-take-rule",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="sun 22:00-00:00",
                        canonical_expression="sun 22:00-24:00",
                        weekdays=frozenset({6}),
                        start_minute=1320,
                        end_minute=0,
                    ),
                )
            ),
            ((9960, 10080),),
            120,
            False,
            id="midnight-terminated-sunday-take-rule",
        ),
        pytest.param(
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="06:00-00:00",
                        canonical_expression="06:00-24:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=360,
                        end_minute=0,
                    ),
                )
            ),
            (
                (360, 1440),
                (1800, 2880),
                (3240, 4320),
                (4680, 5760),
                (6120, 7200),
                (7560, 8640),
                (9000, 10080),
            ),
            7560,
            False,
            id="midnight-terminated-dawn-take-rule",
        ),
    ],
)
def test_build_weekly_schedule_unions_take_rules_and_subtracts_skip_rules(
    windows: WindowConfig,
    expected_intervals: tuple[tuple[int, int], ...],
    expected_active_minutes: int,
    expected_is_full_week: bool,
) -> None:
    schedule = build_weekly_schedule(windows)

    assert schedule.intervals == expected_intervals
    assert schedule.active_minutes == expected_active_minutes
    assert schedule.is_full_week is expected_is_full_week


def test_build_weekly_schedule_reports_zero_active_minutes() -> None:
    windows = WindowConfig(
        take_rules=(
            CaptureWindowRule(
                raw_expression="mon 08:00-12:00",
                canonical_expression="mon 08:00-12:00",
                weekdays=frozenset({0}),
                start_minute=480,
                end_minute=720,
            ),
        ),
        skip_rules=(
            CaptureWindowRule(
                raw_expression="mon",
                canonical_expression="mon",
                weekdays=frozenset({0}),
                start_minute=0,
                end_minute=1440,
            ),
        ),
    )

    schedule = build_weekly_schedule(windows)

    assert schedule.intervals == ()
    assert schedule.active_minutes == 0
    assert schedule.is_full_week is False


@pytest.mark.parametrize(
    ("capture_local_time", "windows", "expected_retained"),
    [
        pytest.param(
            datetime.datetime(2024, 5, 6, 12, 0),
            WindowConfig(),
            True,
            id="no-rules-retain-everything",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 7, 59, 59, 999999),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="08:00-18:00",
                        canonical_expression="08:00-18:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=480,
                        end_minute=1080,
                    ),
                )
            ),
            False,
            id="microsecond-before-the-start-minute",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 8, 0, 0, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="08:00-18:00",
                        canonical_expression="08:00-18:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=480,
                        end_minute=1080,
                    ),
                )
            ),
            True,
            id="start-minute-is-included",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 8, 0, 0, 1),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="08:00-18:00",
                        canonical_expression="08:00-18:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=480,
                        end_minute=1080,
                    ),
                )
            ),
            True,
            id="microsecond-after-the-start-minute",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 17, 59, 59, 999999),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="08:00-18:00",
                        canonical_expression="08:00-18:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=480,
                        end_minute=1080,
                    ),
                )
            ),
            True,
            id="microsecond-before-the-end-minute",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 18, 0, 0, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="08:00-18:00",
                        canonical_expression="08:00-18:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=480,
                        end_minute=1080,
                    ),
                )
            ),
            False,
            id="end-minute-is-excluded",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 7, 12, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon",
                        canonical_expression="mon",
                        weekdays=frozenset({0}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            False,
            id="unlisted-weekday-is-excluded",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 11, 12, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon-thu,sat",
                        canonical_expression="mon-thu,sat",
                        weekdays=frozenset({0, 1, 2, 3, 5}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            True,
            id="comma-combined-saturday-is-included",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 10, 12, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon-thu,sat",
                        canonical_expression="mon-thu,sat",
                        weekdays=frozenset({0, 1, 2, 3, 5}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            False,
            id="comma-combined-friday-is-excluded",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 12, 30),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="08:00-18:00",
                        canonical_expression="08:00-18:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=480,
                        end_minute=1080,
                    ),
                ),
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="12:00-13:00",
                        canonical_expression="12:00-13:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=720,
                        end_minute=780,
                    ),
                ),
            ),
            False,
            id="skip-rule-overrides-the-take-rule",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 12, 23, 59, 59, 999999),
            WindowConfig(
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="mon",
                        canonical_expression="mon",
                        weekdays=frozenset({0}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            True,
            id="skip-only-retains-unlisted-weekdays",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 0, 0),
            WindowConfig(
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="mon",
                        canonical_expression="mon",
                        weekdays=frozenset({0}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            False,
            id="skipped-weekday-starts-at-midnight",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 23, 59, 59, 999999),
            WindowConfig(
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="mon",
                        canonical_expression="mon",
                        weekdays=frozenset({0}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            False,
            id="skipped-weekday-ends-at-midnight",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 7, 0, 0),
            WindowConfig(
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="mon",
                        canonical_expression="mon",
                        weekdays=frozenset({0}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            True,
            id="tuesday-starts-after-the-skipped-monday",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 12, 21, 59, 59, 999999),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="sun 22:00-06:00",
                        canonical_expression="sun 22:00-06:00",
                        weekdays=frozenset({6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            False,
            id="wrapping-window-excludes-the-sunday-evening-before",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 12, 22, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="sun 22:00-06:00",
                        canonical_expression="sun 22:00-06:00",
                        weekdays=frozenset({6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            True,
            id="wrapping-window-starts-on-sunday",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 12, 23, 59, 59, 999999),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="sun 22:00-06:00",
                        canonical_expression="sun 22:00-06:00",
                        weekdays=frozenset({6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            True,
            id="wrapping-window-covers-late-sunday",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 13, 5, 59, 59, 999999),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="sun 22:00-06:00",
                        canonical_expression="sun 22:00-06:00",
                        weekdays=frozenset({6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            True,
            id="wrapping-window-covers-monday-dawn",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 13, 6, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="sun 22:00-06:00",
                        canonical_expression="sun 22:00-06:00",
                        weekdays=frozenset({6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            False,
            id="wrapping-window-ends-at-monday-morning",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 11, 23, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="sun 22:00-06:00",
                        canonical_expression="sun 22:00-06:00",
                        weekdays=frozenset({6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            False,
            id="wrapping-window-does-not-own-saturday-night",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 12, 12, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="00:00-24:00",
                        canonical_expression="00:00-24:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            True,
            id="full-week-window-retains-every-moment",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 23, 0),
            WindowConfig(
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="22:00-06:00",
                        canonical_expression="22:00-06:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            False,
            id="wrapping-skip-window-excludes-late-evening",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 7, 1, 0),
            WindowConfig(
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="22:00-06:00",
                        canonical_expression="22:00-06:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            False,
            id="wrapping-skip-window-excludes-early-morning",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 7, 12, 0),
            WindowConfig(
                skip_rules=(
                    CaptureWindowRule(
                        raw_expression="22:00-06:00",
                        canonical_expression="22:00-06:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=1320,
                        end_minute=360,
                    ),
                )
            ),
            True,
            id="wrapping-skip-window-leaves-midday",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 21, 59, 59, 999999),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="22:00-00:00",
                        canonical_expression="22:00-24:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=1320,
                        end_minute=1440,
                    ),
                )
            ),
            False,
            id="midnight-terminated-window-starts-at-ten",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 22, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="22:00-00:00",
                        canonical_expression="22:00-24:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=1320,
                        end_minute=1440,
                    ),
                )
            ),
            True,
            id="midnight-terminated-window-includes-its-start",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 23, 59, 59, 999999),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="22:00-00:00",
                        canonical_expression="22:00-24:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=1320,
                        end_minute=1440,
                    ),
                )
            ),
            True,
            id="midnight-terminated-window-covers-the-last-microsecond",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 7, 0, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="22:00-00:00",
                        canonical_expression="22:00-24:00",
                        weekdays=frozenset({0, 1, 2, 3, 4, 5, 6}),
                        start_minute=1320,
                        end_minute=1440,
                    ),
                )
            ),
            False,
            id="midnight-terminated-window-excludes-midnight",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 6, 23, 59, 59, 999999),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon",
                        canonical_expression="mon",
                        weekdays=frozenset({0}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            True,
            id="weekday-only-rule-covers-the-last-microsecond",
        ),
        pytest.param(
            datetime.datetime(2024, 5, 7, 0, 0),
            WindowConfig(
                take_rules=(
                    CaptureWindowRule(
                        raw_expression="mon",
                        canonical_expression="mon",
                        weekdays=frozenset({0}),
                        start_minute=0,
                        end_minute=1440,
                    ),
                )
            ),
            False,
            id="weekday-only-rule-stops-at-midnight",
        ),
    ],
)
def test_is_local_time_retained_applies_retention_precedence(
    capture_local_time: datetime.datetime,
    windows: WindowConfig,
    expected_retained: bool,
) -> None:
    assert is_local_time_retained(capture_local_time, windows) is expected_retained


@pytest.mark.parametrize(
    ("previous", "current", "expected_elapsed"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/daytime.jpg"),
                relative_posix_path="daytime.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 16, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/daytime-later.jpg"),
                relative_posix_path="daytime-later.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 18, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            datetime.timedelta(hours=2),
            id="naive-local-pair",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-before.jpg"),
                relative_posix_path="spring-before.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-after.jpg"),
                relative_posix_path="spring-after.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 4, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            datetime.timedelta(hours=1, minutes=30),
            id="offset-aware-spring-pair",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/midnight-before.jpg"),
                relative_posix_path="midnight-before.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 23, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/midnight-after.jpg"),
                relative_posix_path="midnight-after.jpg",
                capture_local_time=datetime.datetime(2024, 5, 7, 0, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            datetime.timedelta(hours=1),
            id="naive-local-pair-across-midnight",
        ),
    ],
)
def test_integrate_active_schedule_returns_wall_clock_elapsed_without_windows(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    expected_elapsed: datetime.timedelta,
) -> None:
    schedule = WeeklySchedule(intervals=((480, 720),))

    elapsed = integrate_active_schedule(
        previous,
        current,
        schedule,
        windows_configured=False,
    )

    assert elapsed == expected_elapsed


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals", "expected_elapsed"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/morning-start.jpg"),
                relative_posix_path="morning-start.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 16, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/morning-end.jpg"),
                relative_posix_path="morning-end.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 16, 45),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(minutes=45),
            id="same-day-window-overlap",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/evening.jpg"),
                relative_posix_path="evening.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 17, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/next-morning.jpg"),
                relative_posix_path="next-morning.jpg",
                capture_local_time=datetime.datetime(2024, 5, 7, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(hours=2),
            id="excluded-night-stitches-to-two-active-hours",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/after-hours.jpg"),
                relative_posix_path="after-hours.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 18, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/after-hours-later.jpg"),
                relative_posix_path="after-hours-later.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 19, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(0),
            id="pair-outside-the-schedule",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/last-active-microsecond.jpg"),
                relative_posix_path="last-active-microsecond.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 17, 59, 59, 999999),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/first-active-microsecond.jpg"),
                relative_posix_path="first-active-microsecond.jpg",
                capture_local_time=datetime.datetime(2024, 5, 7, 8, 0, 0, 1),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(microseconds=2),
            id="sub-second-boundaries-are-exact",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/monday-morning.jpg"),
                relative_posix_path="monday-morning.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/tuesday-morning.jpg"),
                relative_posix_path="tuesday-morning.jpg",
                capture_local_time=datetime.datetime(2024, 5, 7, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            ((480, 720),),
            datetime.timedelta(hours=3),
            id="single-weekday-window",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/two-intervals-start.jpg"),
                relative_posix_path="two-intervals-start.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/two-intervals-end.jpg"),
                relative_posix_path="two-intervals-end.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 14, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            ((480, 600), (660, 720)),
            datetime.timedelta(hours=3),
            id="skip-gap-inside-the-same-day",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/full-day-start.jpg"),
                relative_posix_path="full-day-start.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 0, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/full-day-end.jpg"),
                relative_posix_path="full-day-end.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 23, 59, 59, 999999),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            ((0, 1440),),
            datetime.timedelta(hours=23, minutes=59, seconds=59, microseconds=999999),
            id="whole-day-window",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/empty-schedule-start.jpg"),
                relative_posix_path="empty-schedule-start.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/empty-schedule-end.jpg"),
                relative_posix_path="empty-schedule-end.jpg",
                capture_local_time=datetime.datetime(2024, 5, 7, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            (),
            datetime.timedelta(0),
            id="zero-active-minute-schedule",
        ),
    ],
)
def test_integrate_active_schedule_measures_only_active_schedule_time(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_elapsed: datetime.timedelta,
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == expected_elapsed


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals", "expected_elapsed"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-0130.jpg"),
                relative_posix_path="spring-0130.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-0400.jpg"),
                relative_posix_path="spring-0400.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 4, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            ((8760, 8820),),
            # Spring-forward Sunday has no local 02:00-03:00 hour, so nothing elapses.
            datetime.timedelta(0),
            id="spring-forward-inside-the-window",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/autumn-0230.jpg"),
                relative_posix_path="autumn-0230.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/autumn-0300.jpg"),
                relative_posix_path="autumn-0300.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 3, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            ((8805, 8880),),
            datetime.timedelta(minutes=15),
            id="autumn-fold-inside-the-window",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-0130-excluded.jpg"),
                relative_posix_path="spring-0130-excluded.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/spring-0400-excluded.jpg"),
                relative_posix_path="spring-0400-excluded.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 4, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(0),
            id="spring-forward-inside-an-excluded-window",
        ),
    ],
)
def test_integrate_active_schedule_evaluates_the_offset_change_inside_the_span(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_elapsed: datetime.timedelta,
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == expected_elapsed


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals", "expected_elapsed"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/audit-1750.jpg"),
                relative_posix_path="audit-1750.jpg",
                capture_local_time=datetime.datetime(2024, 10, 26, 17, 50),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/audit-0800.jpg"),
                relative_posix_path="audit-0800.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(minutes=10),
            id="autumn-fallback-inside-an-excluded-overnight-window",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/multinight-1750.jpg"),
                relative_posix_path="multinight-1750.jpg",
                capture_local_time=datetime.datetime(2024, 10, 23, 17, 50),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/multinight-0800.jpg"),
                relative_posix_path="multinight-0800.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(hours=30, minutes=10),
            id="autumn-fallback-inside-excluded-overnight-windows-over-four-nights",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/reverse-spring-0130.jpg"),
                relative_posix_path="reverse-spring-0130.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/reverse-spring-0400.jpg"),
                relative_posix_path="reverse-spring-0400.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 4, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            ((8760, 8820),),
            datetime.timedelta(0),
            id="spring-forward-inside-an-active-window",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/reverse-all-day-0130.jpg"),
                relative_posix_path="reverse-all-day-0130.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/reverse-all-day-0400.jpg"),
                relative_posix_path="reverse-all-day-0400.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 4, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            ((8640, 10080),),
            datetime.timedelta(hours=1, minutes=30),
            id="spring-forward-outside-an-excluded-window",
        ),
        # Minimum phase repeats only weekly; a >1-week span pins the correctness horizon.
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/horizon-prev.jpg"),
                relative_posix_path="horizon-prev.jpg",
                capture_local_time=datetime.datetime(2024, 1, 8, 5, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=5),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/horizon-cur.jpg"),
                relative_posix_path="horizon-cur.jpg",
                capture_local_time=datetime.datetime(2024, 7, 8, 0, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(0),
            ),
            ((0, 9360),),
            datetime.timedelta(days=168, hours=19),
            id="split-minimum-in-the-second-half-of-the-first-week",
        ),
    ],
)
def test_integrate_active_schedule_minimizes_over_the_unobserved_local_clock_transition(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_elapsed: datetime.timedelta,
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == expected_elapsed


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-autumn-previous.jpg"),
                relative_posix_path="bounded-autumn-previous.jpg",
                capture_local_time=datetime.datetime(2024, 10, 26, 17, 50),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-autumn-current.jpg"),
                relative_posix_path="bounded-autumn-current.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            DAILY_0800_1800_INTERVALS,
            id="autumn-fallback-pair",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-spring-previous.jpg"),
                relative_posix_path="bounded-spring-previous.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-spring-current.jpg"),
                relative_posix_path="bounded-spring-current.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 4, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            ((8640, 10080),),
            id="spring-forward-pair",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-naive-previous.jpg"),
                relative_posix_path="bounded-naive-previous.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 23, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-naive-current.jpg"),
                relative_posix_path="bounded-naive-current.jpg",
                capture_local_time=datetime.datetime(2024, 5, 7, 9, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            id="offset-absent-pair",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-equal-previous.jpg"),
                relative_posix_path="bounded-equal-previous.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 7, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-equal-current.jpg"),
                relative_posix_path="bounded-equal-current.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 18, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            DAILY_0800_1800_INTERVALS,
            id="equal-offset-pair",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-multi-week-previous.jpg"),
                relative_posix_path="bounded-multi-week-previous.jpg",
                capture_local_time=datetime.datetime(2024, 10, 20, 3, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/bounded-multi-week-current.jpg"),
                relative_posix_path="bounded-multi-week-current.jpg",
                capture_local_time=datetime.datetime(2024, 11, 3, 3, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            DAILY_0800_1800_INTERVALS,
            id="multi-week-pair",
        ),
    ],
)
def test_integrate_active_schedule_stays_within_the_elapsed_span(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )
    previous_offset = previous.capture_offset
    current_offset = current.capture_offset
    if previous_offset is None or current_offset is None:
        elapsed_span = current.capture_local_time - previous.capture_local_time
    else:
        elapsed_span = (current.capture_local_time - current_offset) - (
            previous.capture_local_time - previous_offset
        )

    assert datetime.timedelta(0) <= elapsed <= elapsed_span


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals", "expected_elapsed"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/same-offset-0730.jpg"),
                relative_posix_path="same-offset-0730.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 7, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/same-offset-0830.jpg"),
                relative_posix_path="same-offset-0830.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 8, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(minutes=30),
            id="single-integral-at-one-offset",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/negative-offset-1730.jpg"),
                relative_posix_path="negative-offset-1730.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 17, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=-5),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/negative-offset-1830.jpg"),
                relative_posix_path="negative-offset-1830.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 18, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=-5),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(minutes=30),
            id="western-offset-keeps-local-window-evaluation",
        ),
    ],
)
def test_integrate_active_schedule_uses_one_integral_when_both_offsets_agree(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_elapsed: datetime.timedelta,
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == expected_elapsed


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/naive-backwards-previous.jpg"),
                relative_posix_path="naive-backwards-previous.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 12, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/naive-backwards-current.jpg"),
                relative_posix_path="naive-backwards-current.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 11, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            id="naive-local-time-goes-backwards",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/identical-previous.jpg"),
                relative_posix_path="identical-previous.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 12, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/identical-current.jpg"),
                relative_posix_path="identical-current.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 12, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            id="naive-local-times-are-identical",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/inverted-instant-previous.jpg"),
                relative_posix_path="inverted-instant-previous.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/inverted-instant-current.jpg"),
                relative_posix_path="inverted-instant-current.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 35),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            DAILY_0800_1800_INTERVALS,
            id="true-instant-goes-backwards-while-local-time-advances",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/equal-instant-previous.jpg"),
                relative_posix_path="equal-instant-previous.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/equal-instant-current.jpg"),
                relative_posix_path="equal-instant-current.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 3, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            DAILY_0800_1800_INTERVALS,
            id="true-instants-are-identical-while-local-time-advances",
        ),
    ],
)
def test_integrate_active_schedule_returns_zero_for_a_non_increasing_interval(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == datetime.timedelta(0)


@pytest.mark.parametrize(
    ("schedule_intervals", "expected_elapsed"),
    [
        pytest.param(((0, 10080),), datetime.timedelta(0), id="full-week-schedule"),
        pytest.param(
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(0),
            id="weekday-daytime-schedule",
        ),
    ],
)
def test_integrate_active_schedule_never_reports_a_negative_fold_pair(
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_elapsed: datetime.timedelta,
) -> None:
    previous = SourceImageRecord(
        path=pathlib.Path("/photos/fold-before.jpg"),
        relative_posix_path="fold-before.jpg",
        capture_local_time=datetime.datetime(2024, 10, 27, 2, 30),
        oriented_dimensions=FrameDimensions(width=6000, height=4000),
        capture_offset=datetime.timedelta(hours=1),
    )
    current = SourceImageRecord(
        path=pathlib.Path("/photos/fold-after.jpg"),
        relative_posix_path="fold-after.jpg",
        capture_local_time=datetime.datetime(2024, 10, 27, 2, 35),
        oriented_dimensions=FrameDimensions(width=6000, height=4000),
        capture_offset=datetime.timedelta(hours=2),
    )

    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == expected_elapsed


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals", "expected_elapsed"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/fallback-0250.jpg"),
                relative_posix_path="fallback-0250.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 50),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/fallback-0245.jpg"),
                relative_posix_path="fallback-0245.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 45),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            ((0, 10080),),
            datetime.timedelta(minutes=55),
            id="autumn-fold-forward-under-a-full-week-schedule",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/fallback-sunday-0250.jpg"),
                relative_posix_path="fallback-sunday-0250.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 50),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/fallback-sunday-0245.jpg"),
                relative_posix_path="fallback-sunday-0245.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 45),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            ((8640, 10080),),
            datetime.timedelta(minutes=55),
            id="autumn-fold-forward-under-an-all-sunday-schedule",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/fallback-window-0250.jpg"),
                relative_posix_path="fallback-window-0250.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 50),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/fallback-window-0245.jpg"),
                relative_posix_path="fallback-window-0245.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 45),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            ((8760, 8820),),
            datetime.timedelta(minutes=10),
            id="autumn-fold-forward-under-sunday-0200-0300",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/fallback-step-0255.jpg"),
                relative_posix_path="fallback-step-0255.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 55),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/fallback-step-0200.jpg"),
                relative_posix_path="fallback-step-0200.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            ((8640, 10080),),
            datetime.timedelta(minutes=5),
            id="autumn-fold-five-minute-step-under-sunday",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/mixed-offset-0300.jpg"),
                relative_posix_path="mixed-offset-0300.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 3, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/mixed-offset-0230.jpg"),
                relative_posix_path="mixed-offset-0230.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 2, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            ((0, 10080),),
            datetime.timedelta(0),
            id="mixed-offset-pair-with-a-backward-local-clock",
        ),
    ],
)
def test_integrate_active_schedule_counts_a_forward_fold_pair(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_elapsed: datetime.timedelta,
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == expected_elapsed


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals", "expected_elapsed"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/night-before.jpg"),
                relative_posix_path="night-before.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 23, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/night-after.jpg"),
                relative_posix_path="night-after.jpg",
                capture_local_time=datetime.datetime(2024, 5, 7, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            ((0, 10080),),
            datetime.timedelta(hours=2, minutes=30),
            id="naive-full-week-equals-wall-clock",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/offset-night-before.jpg"),
                relative_posix_path="offset-night-before.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/offset-night-after.jpg"),
                relative_posix_path="offset-night-after.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 4, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            ((0, 10080),),
            datetime.timedelta(hours=1, minutes=30),
            id="offset-change-does-not-shrink-a-full-week-integral",
        ),
    ],
)
def test_integrate_active_schedule_matches_wall_clock_for_a_full_week_schedule(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_elapsed: datetime.timedelta,
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == expected_elapsed


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals", "expected_elapsed"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/decade-start.jpg"),
                relative_posix_path="decade-start.jpg",
                capture_local_time=datetime.datetime(2020, 1, 6, 0, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/decade-end.jpg"),
                relative_posix_path="decade-end.jpg",
                capture_local_time=datetime.datetime(2030, 1, 7, 0, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(hours=36540),
            id="ten-year-span-over-522-exact-weeks",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/week-start.jpg"),
                relative_posix_path="week-start.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 0, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/week-end.jpg"),
                relative_posix_path="week-end.jpg",
                capture_local_time=datetime.datetime(2024, 5, 13, 0, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
            ),
            DAILY_0800_1800_INTERVALS,
            datetime.timedelta(hours=70),
            id="single-week-span-over-the-same-pattern",
        ),
    ],
)
def test_integrate_active_schedule_keeps_long_spans_exact(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
    expected_elapsed: datetime.timedelta,
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == expected_elapsed


def _oracle_active_minutes_prefix(
    schedule_intervals: tuple[tuple[int, int], ...],
) -> list[int]:
    """Return active-minute prefix sums for each Monday-first week position."""
    active_minutes = [False] * MINUTES_PER_WEEK
    for start_minute, end_minute in schedule_intervals:
        for minute in range(start_minute, end_minute):
            active_minutes[minute] = True
    prefix = [0] * (MINUTES_PER_WEEK + 1)
    for minute, is_active in enumerate(active_minutes):
        prefix[minute + 1] = prefix[minute] + (1 if is_active else 0)
    return prefix


def _oracle_minutes_since_week_epoch(local_time: datetime.datetime) -> int:
    """Return the whole minutes since the Monday-first week epoch."""
    return (local_time.toordinal() - 1) * MINUTES_PER_DAY + local_time.hour * 60 + local_time.minute


def _oracle_active_span(
    prefix: list[int],
    local_start: datetime.datetime,
    local_end: datetime.datetime,
) -> int:
    """Return the active minutes of one naive local span, counted from the prefix sums."""
    start = _oracle_minutes_since_week_epoch(local_start)
    end = _oracle_minutes_since_week_epoch(local_end)
    if end <= start:
        return 0
    start_week, start_position = divmod(start, MINUTES_PER_WEEK)
    end_week, end_position = divmod(end, MINUTES_PER_WEEK)
    if start_week == end_week:
        return prefix[end_position] - prefix[start_position]
    full_week = prefix[MINUTES_PER_WEEK]
    return (
        (full_week - prefix[start_position])
        + (end_week - start_week - 1) * full_week
        + prefix[end_position]
    )


def _oracle_minimum_active_elapsed(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
) -> datetime.timedelta:
    """Return the amended-definition minimum over a one-minute grid of split instants."""
    previous_offset = previous.capture_offset
    current_offset = current.capture_offset
    assert previous_offset is not None
    assert current_offset is not None
    previous_instant = previous.capture_local_time - previous_offset
    current_instant = current.capture_local_time - current_offset
    prefix = _oracle_active_minutes_prefix(schedule_intervals)

    def split_active_minutes(split_instant: datetime.datetime) -> int:
        return _oracle_active_span(
            prefix,
            previous_instant + previous_offset,
            split_instant + previous_offset,
        ) + _oracle_active_span(
            prefix,
            split_instant + current_offset,
            current_instant + current_offset,
        )

    step = datetime.timedelta(minutes=1)
    minimum_minutes: int | None = None
    split_instant = previous_instant
    while split_instant <= current_instant:
        value = split_active_minutes(split_instant)
        minimum_minutes = value if minimum_minutes is None else min(minimum_minutes, value)
        split_instant += step
    if split_instant - step != current_instant:
        value = split_active_minutes(current_instant)
        minimum_minutes = value if minimum_minutes is None else min(minimum_minutes, value)
    assert minimum_minutes is not None
    return datetime.timedelta(minutes=minimum_minutes)


@pytest.mark.parametrize(
    ("previous", "current", "schedule_intervals"),
    [
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/oracle-autumn-previous.jpg"),
                relative_posix_path="oracle-autumn-previous.jpg",
                capture_local_time=datetime.datetime(2024, 10, 26, 17, 50),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/oracle-autumn-current.jpg"),
                relative_posix_path="oracle-autumn-current.jpg",
                capture_local_time=datetime.datetime(2024, 10, 27, 8, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            DAILY_0800_1800_INTERVALS,
            id="plus-two-to-plus-one",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/oracle-spring-previous.jpg"),
                relative_posix_path="oracle-spring-previous.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 1, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/oracle-spring-current.jpg"),
                relative_posix_path="oracle-spring-current.jpg",
                capture_local_time=datetime.datetime(2024, 3, 31, 4, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            ((8760, 8820),),
            id="plus-one-to-plus-two",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/oracle-zero-previous.jpg"),
                relative_posix_path="oracle-zero-previous.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 6, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(0),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/oracle-zero-current.jpg"),
                relative_posix_path="oracle-zero-current.jpg",
                capture_local_time=datetime.datetime(2024, 5, 6, 9, 30),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            DAILY_0800_1800_INTERVALS,
            id="zero-to-plus-one",
        ),
        pytest.param(
            SourceImageRecord(
                path=pathlib.Path("/photos/oracle-multi-week-previous.jpg"),
                relative_posix_path="oracle-multi-week-previous.jpg",
                capture_local_time=datetime.datetime(2024, 10, 20, 3, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=2),
            ),
            SourceImageRecord(
                path=pathlib.Path("/photos/oracle-multi-week-current.jpg"),
                relative_posix_path="oracle-multi-week-current.jpg",
                capture_local_time=datetime.datetime(2024, 11, 3, 3, 0),
                oriented_dimensions=FrameDimensions(width=6000, height=4000),
                capture_offset=datetime.timedelta(hours=1),
            ),
            DAILY_0800_1800_INTERVALS,
            id="two-week-span-across-the-autumn-fallback",
        ),
    ],
)
def test_integrate_active_schedule_matches_a_brute_force_minimum(
    previous: SourceImageRecord,
    current: SourceImageRecord,
    schedule_intervals: tuple[tuple[int, int], ...],
) -> None:
    elapsed = integrate_active_schedule(
        previous,
        current,
        WeeklySchedule(intervals=schedule_intervals),
        windows_configured=True,
    )

    assert elapsed == _oracle_minimum_active_elapsed(previous, current, schedule_intervals)


def test_audit_reproducer_produces_no_temporal_gap_at_a_ten_minute_cadence() -> None:
    previous = SourceImageRecord(
        path=pathlib.Path("/photos/audit-gap-1750.jpg"),
        relative_posix_path="audit-gap-1750.jpg",
        capture_local_time=datetime.datetime(2024, 10, 26, 17, 50),
        oriented_dimensions=FrameDimensions(width=6000, height=4000),
        capture_offset=datetime.timedelta(hours=2),
    )
    current = SourceImageRecord(
        path=pathlib.Path("/photos/audit-gap-0800.jpg"),
        relative_posix_path="audit-gap-0800.jpg",
        capture_local_time=datetime.datetime(2024, 10, 27, 8, 0),
        oriented_dimensions=FrameDimensions(width=6000, height=4000),
        capture_offset=datetime.timedelta(hours=1),
    )

    analysis = analyze_cadence_and_gaps(
        (previous, current),
        configured_cadence=datetime.timedelta(minutes=10),
        gap_multiplier=1.5,
        gap_mode=GapMode.SLATE,
        schedule=WeeklySchedule(intervals=DAILY_0800_1800_INTERVALS),
    )

    assert analysis.temporal_gaps == ()
