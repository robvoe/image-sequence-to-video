"""Verify package-logger ownership, progress-bar gating and active-bar log routing."""

import collections.abc
import io
import logging
import sys
import typing

import pytest
import tqdm

from i2v._progress import ProgressController, configure_cli_logging

PACKAGE_LOGGER_NAME = "i2v"
# A module logger child of the package logger, like the one a pipeline stage uses.
MODULE_LOGGER_NAME = "i2v.pass1"


class _FakeTerminal(io.StringIO):
    """Stand in for an interactive stderr while recording every written byte."""

    def isatty(self) -> bool:
        return True


class _RecordingHandler(logging.Handler):
    """Collect formatted records to prove what a caller-configured handler receives."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


class _RecordingBar:
    """Stand in for a rendering `tqdm` bar while recording how the code drives it."""

    def __init__(self, **construction_arguments: object) -> None:
        self.construction_arguments = construction_arguments
        self.updated_steps: list[float | int | None] = []
        self.refresh_count = 0
        self.is_closed = False
        self.total: float | int | None = None

    def update(self, steps: float | int | None = 1) -> None:
        self.updated_steps.append(steps)

    def refresh(self) -> None:
        self.refresh_count += 1

    def close(self) -> None:
        self.is_closed = True


@pytest.fixture
def recording_tqdm_bars(monkeypatch: pytest.MonkeyPatch) -> list[_RecordingBar]:
    """Replace the `tqdm` constructor with a stand-in bar that records its calls."""
    constructed_bars: list[_RecordingBar] = []

    def build_recording_bar(**construction_arguments: object) -> _RecordingBar:
        recording_bar = _RecordingBar(**construction_arguments)
        constructed_bars.append(recording_bar)
        return recording_bar

    monkeypatch.setattr(tqdm, "tqdm", build_recording_bar)
    return constructed_bars


@pytest.fixture(autouse=True)
def isolated_package_logger() -> collections.abc.Iterator[None]:
    """Detach pre-existing package handlers so every case starts from a bare logger."""
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    saved_handlers = list(package_logger.handlers)
    saved_level = package_logger.level
    saved_propagate = package_logger.propagate
    package_logger.handlers.clear()
    # `pytest` attaches a capture handler to every non-propagating logger, and such a
    # handler would read as a caller handler; propagating keeps this case's logger bare.
    package_logger.propagate = True
    try:
        yield
    finally:
        package_logger.handlers.clear()
        package_logger.handlers.extend(saved_handlers)
        package_logger.setLevel(saved_level)
        package_logger.propagate = saved_propagate


@pytest.mark.parametrize(
    ("stderr_is_a_terminal", "has_caller_handler", "expected_progress_allowed"),
    [
        pytest.param(True, False, True, id="interactive-terminal-and-no-caller-handler"),
        pytest.param(False, False, False, id="redirected-stderr"),
        pytest.param(True, True, False, id="caller-configured-package-handler"),
    ],
)
def test_configure_cli_logging_reports_progress_allowed_status(
    stderr_is_a_terminal: bool,
    has_caller_handler: bool,
    expected_progress_allowed: bool,
) -> None:
    stderr_stream: io.StringIO = _FakeTerminal() if stderr_is_a_terminal else io.StringIO()
    if has_caller_handler:
        logging.getLogger(PACKAGE_LOGGER_NAME).addHandler(logging.NullHandler())

    with configure_cli_logging(stderr=stderr_stream) as session:
        assert session.progress_allowed is expected_progress_allowed


@pytest.mark.parametrize(
    ("previous_level", "previous_propagate"),
    [
        pytest.param(logging.INFO, False, id="previously-info-and-non-propagating"),
        pytest.param(logging.WARNING, True, id="previously-warning-and-propagating"),
    ],
)
def test_configure_cli_logging_restores_the_package_logger_on_exit(
    previous_level: int,
    previous_propagate: bool,
) -> None:
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    package_logger.setLevel(previous_level)
    package_logger.propagate = previous_propagate
    saved_handlers = tuple(package_logger.handlers)

    with configure_cli_logging(stderr=io.StringIO()):
        assert package_logger.level == logging.DEBUG
        assert package_logger.propagate is False
        assert len(package_logger.handlers) == 1

    assert package_logger.level == previous_level
    assert package_logger.propagate is previous_propagate
    assert tuple(package_logger.handlers) == saved_handlers


@pytest.mark.parametrize(
    "raised_error",
    [
        pytest.param(RuntimeError("ffmpeg encode failed"), id="body-raises"),
    ],
)
def test_configure_cli_logging_restores_the_package_logger_when_the_body_raises(
    raised_error: RuntimeError,
) -> None:
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    saved_handlers = tuple(package_logger.handlers)
    saved_level = package_logger.level
    saved_propagate = package_logger.propagate

    with pytest.raises(RuntimeError), configure_cli_logging(stderr=io.StringIO()):
        raise raised_error

    assert package_logger.level == saved_level
    assert package_logger.propagate is saved_propagate
    assert tuple(package_logger.handlers) == saved_handlers


@pytest.mark.parametrize(
    "caller_handler_level",
    [
        pytest.param(logging.DEBUG, id="caller-debug-handler"),
    ],
)
def test_configure_cli_logging_leaves_a_caller_handler_configuration_untouched(
    caller_handler_level: int,
) -> None:
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    caller_handler = _RecordingHandler()
    caller_handler.setLevel(caller_handler_level)
    package_logger.addHandler(caller_handler)
    package_logger.setLevel(logging.DEBUG)
    package_logger.propagate = True

    with configure_cli_logging(stderr=_FakeTerminal()) as session:
        logging.getLogger(MODULE_LOGGER_NAME).debug("corrupt image header: IMG_0001.JPG")

        assert package_logger.level == logging.DEBUG
        assert tuple(package_logger.handlers) == (caller_handler,)
        assert package_logger.propagate is True
        assert session.progress_allowed is False

    assert caller_handler.messages == ["corrupt image header: IMG_0001.JPG"]


@pytest.mark.parametrize(
    ("log_level", "log_message", "expected_stderr_text"),
    [
        pytest.param(
            logging.INFO,
            "Encoded 3 Video Frames (3 source, 0 gap slate, 0 skipped) to timelapse.mp4",
            "INFO: Encoded 3 Video Frames (3 source, 0 gap slate, 0 skipped) to timelapse.mp4\n",
            id="info-line-at-the-handler-threshold",
        ),
        pytest.param(
            logging.WARNING,
            "corrupt image header: 3 Source Images skipped",
            "WARNING: corrupt image header: 3 Source Images skipped\n",
            id="warning-line-carries-level-and-message",
        ),
        pytest.param(
            logging.ERROR,
            "ffmpeg executable not found",
            "ERROR: ffmpeg executable not found\n",
            id="error-line",
        ),
        pytest.param(
            logging.DEBUG,
            "corrupt image header: IMG_0001.JPG",
            "",
            id="per-image-debug-stays-off-the-default-stderr",
        ),
    ],
)
def test_configure_cli_logging_renders_only_info_and_above_on_stderr(
    log_level: int,
    log_message: str,
    expected_stderr_text: str,
) -> None:
    stderr_stream = io.StringIO()

    with configure_cli_logging(stderr=stderr_stream):
        logging.getLogger(MODULE_LOGGER_NAME).log(log_level, log_message)

    assert stderr_stream.getvalue() == expected_stderr_text


@pytest.mark.parametrize(
    "diagnostic_message",
    [
        pytest.param("Reconciled the Pass 2 progress total after a decode skip", id="warning"),
    ],
)
def test_configure_cli_logging_routes_active_bar_diagnostics_through_tqdm_write(
    diagnostic_message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stderr_stream = _FakeTerminal()
    written_lines: list[tuple[str, typing.TextIO | None]] = []

    def _record_tqdm_write(message: str, file: typing.TextIO | None = None) -> None:
        written_lines.append((message, file))

    monkeypatch.setattr(tqdm.tqdm, "write", _record_tqdm_write)

    with configure_cli_logging(stderr=stderr_stream) as session:
        controller = session.build_progress_controller(no_progress=False)
        with controller.open_pass2_bar(total=4):
            logging.getLogger(MODULE_LOGGER_NAME).warning(diagnostic_message)

    assert written_lines == [(f"WARNING: {diagnostic_message}", stderr_stream)]
    assert diagnostic_message not in stderr_stream.getvalue()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "diagnostic_message",
    [
        pytest.param("Finished Pass 1 with 3 Source Images", id="warning-after-bar-closed"),
    ],
)
def test_configure_cli_logging_writes_directly_when_no_bar_is_rendering(
    diagnostic_message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr_stream = _FakeTerminal()
    written_lines: list[str] = []

    def _record_tqdm_write(message: str, file: typing.TextIO | None = None) -> None:
        written_lines.append(message)

    monkeypatch.setattr(tqdm.tqdm, "write", _record_tqdm_write)

    with configure_cli_logging(stderr=stderr_stream) as session:
        controller = session.build_progress_controller(no_progress=False)
        with controller.open_pass1_bar(total=3, leave=False):
            pass
        logging.getLogger(MODULE_LOGGER_NAME).warning(diagnostic_message)

    assert written_lines == []
    assert stderr_stream.getvalue().endswith(f"WARNING: {diagnostic_message}\n")


@pytest.mark.parametrize(
    "diagnostic_message",
    [
        pytest.param("Skipped a corrupt image header", id="warning-while-a-suppressed-bar-is-open"),
    ],
)
def test_configure_cli_logging_writes_directly_while_a_suppressed_bar_is_open(
    diagnostic_message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr_stream = _FakeTerminal()
    routed_messages: list[str] = []

    def _record_tqdm_write(message: str, file: typing.TextIO | None = None) -> None:
        routed_messages.append(message)

    monkeypatch.setattr(tqdm.tqdm, "write", _record_tqdm_write)

    with configure_cli_logging(stderr=stderr_stream) as session:
        controller = session.build_progress_controller(no_progress=True)
        with controller.open_pass1_bar(total=3, leave=False):
            logging.getLogger(MODULE_LOGGER_NAME).warning(diagnostic_message)

    assert routed_messages == []
    assert stderr_stream.getvalue() == f"WARNING: {diagnostic_message}\n"


def test_configure_cli_logging_defaults_its_diagnostics_to_sys_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_stderr_stream = _FakeTerminal()
    monkeypatch.setattr(sys, "stderr", default_stderr_stream)

    with configure_cli_logging():
        logging.getLogger(MODULE_LOGGER_NAME).warning("ffmpeg executable not found")

    assert default_stderr_stream.getvalue() == "WARNING: ffmpeg executable not found\n"


def test_progress_controller_defaults_its_bar_stream_to_sys_stderr(
    monkeypatch: pytest.MonkeyPatch,
    recording_tqdm_bars: list[_RecordingBar],
) -> None:
    default_stderr_stream = _FakeTerminal()
    monkeypatch.setattr(sys, "stderr", default_stderr_stream)

    controller = ProgressController(enabled=True)

    with controller.open_pass2_bar(total=2):
        pass

    assert recording_tqdm_bars[0].construction_arguments["file"] is default_stderr_stream


def test_configure_cli_logging_leaves_the_root_logger_and_its_records_alone() -> None:
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    # Another suite may leave the package logger at any level, and the boundary restores
    # exactly that level on exit; pinning one that admits WARNING keeps this case about
    # record routing instead of about ambient level filtering.
    package_logger.setLevel(logging.DEBUG)
    root_logger = logging.getLogger()
    saved_handlers = tuple(root_logger.handlers)
    saved_level = root_logger.level
    root_recording_handler = _RecordingHandler()
    root_logger.addHandler(root_recording_handler)
    try:
        with configure_cli_logging(stderr=_FakeTerminal()):
            assert tuple(root_logger.handlers) == (*saved_handlers, root_recording_handler)
            assert root_logger.level == saved_level
            # The package logger stops propagating, so an active boundary never feeds
            # the root handler and cannot duplicate a caller's diagnostics.
            logging.getLogger(MODULE_LOGGER_NAME).warning("inside the boundary")
        logging.getLogger(MODULE_LOGGER_NAME).warning("after the boundary")
    finally:
        root_logger.removeHandler(root_recording_handler)

    # Exactly one post-boundary record proves the boundary restored propagation once
    # and left no second handler behind.
    assert root_recording_handler.messages == ["after the boundary"]


@pytest.mark.parametrize(
    ("stderr_is_a_terminal", "has_caller_handler", "no_progress", "expected_enabled"),
    [
        pytest.param(True, False, False, True, id="interactive-terminal-without-no-progress"),
        pytest.param(True, False, True, False, id="no-progress-flag"),
        pytest.param(False, False, False, False, id="redirected-stderr"),
        pytest.param(True, True, False, False, id="caller-configured-package-handler"),
    ],
)
def test_build_progress_controller_enables_bars_only_for_eligible_output(
    stderr_is_a_terminal: bool,
    has_caller_handler: bool,
    no_progress: bool,
    expected_enabled: bool,
) -> None:
    stderr_stream: io.StringIO = _FakeTerminal() if stderr_is_a_terminal else io.StringIO()
    if has_caller_handler:
        logging.getLogger(PACKAGE_LOGGER_NAME).addHandler(logging.NullHandler())

    with configure_cli_logging(stderr=stderr_stream) as session:
        controller = session.build_progress_controller(no_progress=no_progress)

        assert controller.enabled is expected_enabled


@pytest.mark.parametrize(
    ("stderr_is_a_terminal", "has_caller_handler", "no_progress"),
    [
        pytest.param(True, False, True, id="no-progress-flag"),
        pytest.param(False, False, False, id="redirected-stderr"),
        pytest.param(True, True, False, id="caller-configured-package-handler"),
    ],
)
def test_disabled_progress_controller_constructs_no_bar_and_writes_nothing(
    stderr_is_a_terminal: bool,
    has_caller_handler: bool,
    no_progress: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr_stream: io.StringIO = _FakeTerminal() if stderr_is_a_terminal else io.StringIO()
    if has_caller_handler:
        logging.getLogger(PACKAGE_LOGGER_NAME).addHandler(logging.NullHandler())

    def _reject_bar_construction(**keyword_arguments: object) -> typing.NoReturn:
        raise AssertionError(f"a suppressed progress bar was constructed: {keyword_arguments}")

    monkeypatch.setattr(tqdm, "tqdm", _reject_bar_construction)

    with configure_cli_logging(stderr=stderr_stream) as session:
        controller = session.build_progress_controller(no_progress=no_progress)
        with controller.open_pass1_bar(total=4, leave=False) as pass1_handle:
            pass1_handle.advance(2)
            assert session.active_bar_count == 0
        with controller.open_pass2_bar(total=10) as pass2_handle:
            pass2_handle.set_total(9)
            assert session.active_bar_count == 0

    assert stderr_stream.getvalue() == ""
    assert pass1_handle.completed == 2
    assert pass1_handle.total == 4
    assert pass1_handle.leave is False
    assert pass2_handle.total == 9
    assert pass2_handle.leave is True


@pytest.mark.parametrize(
    ("leave", "total", "advance_steps", "new_total", "expected_completed"),
    [
        pytest.param(False, 5, (1, 1, 2), 5, 4, id="dry-run-bar-auto-clears"),
        pytest.param(True, 3, (1, 1, 1), 3, 3, id="full-run-bar-stays-visible"),
        pytest.param(True, 8, (5,), 6, 5, id="reconciled-total-shrinks-planned-total"),
    ],
)
def test_pass1_bar_handle_tracks_leave_completed_and_total(
    leave: bool,
    total: int,
    advance_steps: tuple[int, ...],
    new_total: int,
    expected_completed: int,
) -> None:
    controller = ProgressController(enabled=False)

    with controller.open_pass1_bar(total=total, leave=leave) as pass1_handle:
        for steps in advance_steps:
            pass1_handle.advance(steps)
        pass1_handle.set_total(new_total)

    assert pass1_handle.completed == expected_completed
    assert pass1_handle.total == new_total
    assert pass1_handle.leave is leave


@pytest.mark.parametrize(
    ("total", "advance_steps", "new_total", "expected_completed"),
    [
        pytest.param(10, (1, 1, 1), 12, 3, id="three-emitted-video-frames"),
        pytest.param(2, (), 2, 0, id="bar-opened-without-progress"),
    ],
)
def test_pass2_bar_handle_always_keeps_its_line(
    total: int,
    advance_steps: tuple[int, ...],
    new_total: int,
    expected_completed: int,
) -> None:
    controller = ProgressController(enabled=False)

    with controller.open_pass2_bar(total=total) as pass2_handle:
        assert pass2_handle.leave is True
        for steps in advance_steps:
            pass2_handle.advance(steps)
        pass2_handle.set_total(new_total)

    assert pass2_handle.completed == expected_completed
    assert pass2_handle.total == new_total


@pytest.mark.parametrize(
    "expected_bar_count",
    [
        pytest.param(2, id="one-bar-per-pass"),
    ],
)
def test_opened_bars_lists_handles_in_opening_order(expected_bar_count: int) -> None:
    controller = ProgressController(enabled=False)

    with (
        controller.open_pass1_bar(total=2, leave=False) as pass1_handle,
        controller.open_pass2_bar(total=3) as pass2_handle,
    ):
        assert len(controller.opened_bars) == expected_bar_count
        assert controller.opened_bars[0] is pass1_handle
        assert controller.opened_bars[1] is pass2_handle


def test_enabled_progress_bars_forward_label_unit_stream_and_leave_to_tqdm(
    recording_tqdm_bars: list[_RecordingBar],
) -> None:
    stderr_stream = _FakeTerminal()
    controller = ProgressController(enabled=True, stderr=stderr_stream)

    with controller.open_pass1_bar(total=4, leave=False), controller.open_pass2_bar(total=6):
        pass

    assert [bar.construction_arguments for bar in recording_tqdm_bars] == [
        {"total": 4, "desc": "Pass 1", "unit": "img", "file": stderr_stream, "leave": False},
        {"total": 6, "desc": "Pass 2", "unit": "frame", "file": stderr_stream, "leave": True},
    ]


@pytest.mark.parametrize(
    ("total", "advance_steps", "new_total", "expected_updated_steps"),
    [
        pytest.param(4, (1, 2), 6, [1, 2], id="frame-bar-updates-and-reconciles"),
    ],
)
def test_enabled_progress_bar_forwards_updates_to_its_tqdm_bar(
    total: int,
    advance_steps: tuple[int, ...],
    new_total: int,
    expected_updated_steps: list[float | int | None],
    recording_tqdm_bars: list[_RecordingBar],
) -> None:
    controller = ProgressController(enabled=True, stderr=_FakeTerminal())
    with controller.open_pass2_bar(total=total) as pass2_handle:
        for steps in advance_steps:
            pass2_handle.advance(steps)
        pass2_handle.set_total(new_total)

    assert pass2_handle.completed == sum(advance_steps)
    assert pass2_handle.total == new_total
    assert recording_tqdm_bars[0].updated_steps == expected_updated_steps
    assert recording_tqdm_bars[0].total == new_total
    assert recording_tqdm_bars[0].refresh_count == 1
    assert recording_tqdm_bars[0].is_closed


@pytest.mark.parametrize(
    "close_error",
    [
        pytest.param(OSError("stderr stream is closed"), id="terminal-close-raises"),
    ],
)
def test_bar_handle_releases_the_active_bar_count_when_closing_raises(
    close_error: OSError,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr_stream = _FakeTerminal()

    def _raise_close_error(self: "tqdm.tqdm[typing.Never]") -> typing.NoReturn:
        raise close_error

    monkeypatch.setattr(tqdm.tqdm, "close", _raise_close_error)

    with configure_cli_logging(stderr=stderr_stream) as session:
        controller = session.build_progress_controller(no_progress=False)

        with pytest.raises(OSError), controller.open_pass1_bar(total=2, leave=False):
            assert session.active_bar_count == 1

        assert session.active_bar_count == 0


@pytest.mark.parametrize(
    ("enabled", "expected_active_bar_count"),
    [
        pytest.param(True, 1, id="enabled-bar-counts-while-it-renders"),
        pytest.param(False, 0, id="disabled-bar-never-counts"),
    ],
)
def test_active_bar_count_tracks_only_enabled_bars(
    enabled: bool,
    expected_active_bar_count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stderr_stream = _FakeTerminal()
    if not enabled:

        def _reject_bar_construction(**keyword_arguments: object) -> typing.NoReturn:
            raise AssertionError(f"a disabled progress bar was constructed: {keyword_arguments}")

        monkeypatch.setattr(tqdm, "tqdm", _reject_bar_construction)

    with configure_cli_logging(stderr=stderr_stream) as session:
        controller = ProgressController(enabled=enabled, stderr=stderr_stream, session=session)
        with controller.open_pass1_bar(total=2, leave=False):
            assert session.active_bar_count == expected_active_bar_count
        assert session.active_bar_count == 0
