"""Verify bounded category warning aggregation and per-image DEBUG diagnostics."""

import collections.abc
import logging
import pathlib

import pytest

from i2v._warnings import CategoryWarningAggregator

# The `caplog` handler sits on the root logger, so a dedicated child of the package
# logger lets a case raise this logger's level without touching the package logger.
AGGREGATION_LOGGER_NAME = "i2v.warning-aggregation-tests"
PACKAGE_LOGGER_NAME = "i2v"


def format_skip_summary(category: str, count: int) -> str:
    """Render a skip summary the way a Pass-1 caller wording it for the console would."""
    return f"{category}: {count} Source Images skipped"


@pytest.fixture(autouse=True)
def propagating_package_logger() -> collections.abc.Iterator[None]:
    """Let records reach the `caplog` root handler whatever the earlier cases left behind."""
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    saved_handlers = list(package_logger.handlers)
    saved_level = package_logger.level
    saved_propagate = package_logger.propagate
    package_logger.handlers.clear()
    package_logger.propagate = True
    try:
        yield
    finally:
        package_logger.handlers.clear()
        package_logger.handlers.extend(saved_handlers)
        package_logger.setLevel(saved_level)
        package_logger.propagate = saved_propagate


@pytest.mark.parametrize(
    ("recorded_items", "expected_debug_messages"),
    [
        pytest.param(
            (("corrupt image header", "2026-05-01/IMG_0001.JPG", None),),
            ["corrupt image header: 2026-05-01/IMG_0001.JPG"],
            id="single-image-without-detail",
        ),
        pytest.param(
            (("undecodable image data", "IMG_0007.JPG", "truncated JPEG stream"),),
            ["undecodable image data: IMG_0007.JPG (truncated JPEG stream)"],
            id="single-image-with-detail",
        ),
        pytest.param(
            (
                ("corrupt image header", "2026-05-01/IMG_0001.JPG", None),
                ("missing capture timestamp", "2026-05-01/IMG_0002.JPG", None),
                ("corrupt image header", "2026-05-01/IMG_0003.JPG", None),
            ),
            [
                "corrupt image header: 2026-05-01/IMG_0001.JPG",
                "missing capture timestamp: 2026-05-01/IMG_0002.JPG",
                "corrupt image header: 2026-05-01/IMG_0003.JPG",
            ],
            id="three-images-across-two-categories-in-recording-order",
        ),
    ],
)
def test_record_item_logs_one_debug_line_per_image(
    recorded_items: tuple[tuple[str, str, str | None], ...],
    expected_debug_messages: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    aggregator = CategoryWarningAggregator(logging.getLogger(AGGREGATION_LOGGER_NAME))

    with caplog.at_level(logging.DEBUG, logger=AGGREGATION_LOGGER_NAME):
        for category, relative_posix_path, detail in recorded_items:
            aggregator.record_item(category, relative_posix_path, detail)

    assert [record.message for record in caplog.records] == expected_debug_messages
    assert {record.levelno for record in caplog.records} == {logging.DEBUG}
    assert {record.name for record in caplog.records} == {AGGREGATION_LOGGER_NAME}


@pytest.mark.parametrize(
    ("relative_posix_path", "expected_debug_message"),
    [
        pytest.param(
            "2026-05-01/IMG_0001.JPG",
            "corrupt image header: 2026-05-01/IMG_0001.JPG",
            id="nested-day-directory",
        ),
        pytest.param(
            "IMG_0002.JPG",
            "corrupt image header: IMG_0002.JPG",
            id="top-level-image",
        ),
        pytest.param(
            "2026-05-01/camera-a/IMG_0003.JPG",
            "corrupt image header: 2026-05-01/camera-a/IMG_0003.JPG",
            id="deeply-nested-image",
        ),
    ],
)
def test_record_item_never_logs_a_host_filesystem_root(
    relative_posix_path: str,
    expected_debug_message: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Resolving the relative path against the working directory would manufacture the
    # host root, so the working directory is the host directory a leak would expose.
    monkeypatch.chdir(tmp_path)
    host_path = tmp_path / relative_posix_path
    aggregator = CategoryWarningAggregator(logging.getLogger(AGGREGATION_LOGGER_NAME))

    with caplog.at_level(logging.DEBUG, logger=AGGREGATION_LOGGER_NAME):
        aggregator.record_item("corrupt image header", host_path.relative_to(tmp_path).as_posix())

    single_record_message = caplog.records[0].message
    assert single_record_message == expected_debug_message
    assert str(tmp_path) not in single_record_message


@pytest.mark.parametrize(
    ("recorded_items", "expected_counts", "expected_total_count"),
    [
        pytest.param(
            (
                ("corrupt image header", "IMG_0001.JPG", None),
                ("corrupt image header", "IMG_0002.JPG", None),
                ("missing capture timestamp", "IMG_0003.JPG", None),
            ),
            (("corrupt image header", 2), ("missing capture timestamp", 1)),
            3,
            id="two-categories-with-distinct-counts",
        ),
        pytest.param(
            (("corrupt image header", "IMG_0001.JPG", None),),
            (("corrupt image header", 1),),
            1,
            id="single-recorded-category",
        ),
        pytest.param(
            (
                ("undecodable image data", "IMG_0001.JPG", None),
                ("undecodable image data", "IMG_0002.JPG", None),
                ("undecodable image data", "IMG_0003.JPG", None),
                ("undecodable image data", "IMG_0004.JPG", None),
                ("undecodable image data", "IMG_0005.JPG", None),
                ("undecodable image data", "IMG_0006.JPG", None),
                ("undecodable image data", "IMG_0007.JPG", None),
            ),
            (("undecodable image data", 7),),
            7,
            id="one-category-with-seven-images",
        ),
    ],
)
def test_count_for_accumulates_each_category_and_its_total(
    recorded_items: tuple[tuple[str, str, str | None], ...],
    expected_counts: tuple[tuple[str, int], ...],
    expected_total_count: int,
) -> None:
    aggregator = CategoryWarningAggregator(logging.getLogger(AGGREGATION_LOGGER_NAME))

    for category, relative_posix_path, detail in recorded_items:
        aggregator.record_item(category, relative_posix_path, detail)

    for category, expected_count in expected_counts:
        assert aggregator.count_for(category) == expected_count
    assert aggregator.total_count == expected_total_count


@pytest.mark.parametrize(
    ("recorded_categories", "unrecorded_category"),
    [
        pytest.param(
            ("corrupt image header",), "missing capture timestamp", id="unrelated-category"
        ),
        pytest.param((), "corrupt image header", id="nothing-recorded-yet"),
    ],
)
def test_count_for_is_zero_for_a_category_without_recorded_images(
    recorded_categories: tuple[str, ...],
    unrecorded_category: str,
) -> None:
    aggregator = CategoryWarningAggregator(logging.getLogger(AGGREGATION_LOGGER_NAME))
    for category in recorded_categories:
        aggregator.record_item(category, "IMG_0001.JPG")

    assert aggregator.count_for(unrecorded_category) == 0
    assert aggregator.total_count == len(recorded_categories)


@pytest.mark.parametrize(
    ("recorded_items", "expected_warning_messages"),
    [
        pytest.param(
            (
                ("corrupt image header", "IMG_0001.JPG", None),
                ("corrupt image header", "IMG_0002.JPG", None),
                ("missing capture timestamp", "IMG_0003.JPG", None),
            ),
            [
                "corrupt image header: 2 Source Images skipped",
                "missing capture timestamp: 1 Source Images skipped",
            ],
            id="one-warning-per-category-in-insertion-order",
        ),
        pytest.param(
            (
                ("missing capture timestamp", "IMG_0001.JPG", None),
                ("corrupt image header", "IMG_0002.JPG", None),
            ),
            [
                "missing capture timestamp: 1 Source Images skipped",
                "corrupt image header: 1 Source Images skipped",
            ],
            id="recording-order-differs-from-alphabetical-order",
        ),
    ],
)
def test_emit_summaries_emits_one_warning_per_recorded_category(
    recorded_items: tuple[tuple[str, str, str | None], ...],
    expected_warning_messages: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    aggregator = CategoryWarningAggregator(logging.getLogger(AGGREGATION_LOGGER_NAME))
    for category, relative_posix_path, detail in recorded_items:
        aggregator.record_item(category, relative_posix_path, detail)

    with caplog.at_level(logging.DEBUG, logger=AGGREGATION_LOGGER_NAME):
        aggregator.emit_summaries(format_skip_summary)

    warning_messages = [
        record.message for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert warning_messages == expected_warning_messages


@pytest.mark.parametrize(
    ("recorded_item", "expected_summary"),
    [
        pytest.param(
            ("undecodable image data", "IMG_0004.JPG", "truncated JPEG stream"),
            "undecodable image data: 1 Source Images skipped",
            id="item-detail-does-not-reach-the-summary",
        ),
    ],
)
def test_emit_summaries_derives_each_summary_from_the_category_and_count_only(
    recorded_item: tuple[str, str, str | None],
    expected_summary: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aggregator = CategoryWarningAggregator(logging.getLogger(AGGREGATION_LOGGER_NAME))
    category, relative_posix_path, detail = recorded_item
    aggregator.record_item(category, relative_posix_path, detail)
    recorded_formatter_arguments: list[tuple[str, int]] = []

    def record_formatter_arguments(summary_category: str, summary_count: int) -> str:
        recorded_formatter_arguments.append((summary_category, summary_count))
        return f"{summary_category}: {summary_count} Source Images skipped"

    with caplog.at_level(logging.DEBUG, logger=AGGREGATION_LOGGER_NAME):
        aggregator.emit_summaries(record_formatter_arguments)

    warning_messages = [
        record.message for record in caplog.records if record.levelno == logging.WARNING
    ]
    assert warning_messages == [expected_summary]
    # The item detail must not reach the formatter, so only the category and its count
    # arrive; a leak into either the category or the message fails this case.
    assert recorded_formatter_arguments == [("undecodable image data", 1)]


@pytest.mark.parametrize(
    "recorded_items",
    [
        pytest.param((), id="nothing-recorded"),
    ],
)
def test_emit_summaries_without_recorded_images_logs_no_warning(
    recorded_items: tuple[tuple[str, str, str | None], ...],
    caplog: pytest.LogCaptureFixture,
) -> None:
    aggregator = CategoryWarningAggregator(logging.getLogger(AGGREGATION_LOGGER_NAME))
    for category, relative_posix_path, detail in recorded_items:
        aggregator.record_item(category, relative_posix_path, detail)

    with caplog.at_level(logging.DEBUG, logger=AGGREGATION_LOGGER_NAME):
        aggregator.emit_summaries(format_skip_summary)

    assert [record.message for record in caplog.records] == []


@pytest.mark.parametrize(
    ("recorded_items", "expected_debug_count", "expected_warning_count"),
    [
        pytest.param(
            (
                ("corrupt image header", "IMG_0001.JPG", None),
                ("corrupt image header", "IMG_0002.JPG", None),
                ("corrupt image header", "IMG_0003.JPG", None),
                ("corrupt image header", "IMG_0004.JPG", None),
                ("corrupt image header", "IMG_0005.JPG", None),
                ("corrupt image header", "IMG_0006.JPG", None),
            ),
            6,
            1,
            id="six-images-one-category",
        ),
        pytest.param(
            (
                ("corrupt image header", "IMG_0001.JPG", None),
                ("missing capture timestamp", "IMG_0002.JPG", None),
                ("corrupt image header", "IMG_0003.JPG", None),
                ("missing capture timestamp", "IMG_0004.JPG", None),
            ),
            4,
            2,
            id="four-images-across-two-categories",
        ),
    ],
)
def test_warning_volume_stays_bounded_per_category(
    recorded_items: tuple[tuple[str, str, str | None], ...],
    expected_debug_count: int,
    expected_warning_count: int,
    caplog: pytest.LogCaptureFixture,
) -> None:
    aggregator = CategoryWarningAggregator(logging.getLogger(AGGREGATION_LOGGER_NAME))

    with caplog.at_level(logging.DEBUG, logger=AGGREGATION_LOGGER_NAME):
        for category, relative_posix_path, detail in recorded_items:
            aggregator.record_item(category, relative_posix_path, detail)
        aggregator.emit_summaries(format_skip_summary)

    debug_records = [record for record in caplog.records if record.levelno == logging.DEBUG]
    warning_records = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert len(debug_records) == expected_debug_count
    assert len(warning_records) == expected_warning_count
