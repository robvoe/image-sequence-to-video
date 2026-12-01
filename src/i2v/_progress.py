"""Own the package logger and the per-pass progress bars of one CLI invocation."""

import collections.abc
import contextlib
import dataclasses
import logging
import sys
import types
import typing

import tqdm

PACKAGE_LOGGER_NAME = "i2v"
# The level word plus the message is enough context for a CLI; timestamps would bury
# the diagnostic next to a rendered progress bar.
LOG_FORMAT = "%(levelname)s: %(message)s"
# Module loggers must evaluate DEBUG records, because per-image evidence is DEBUG.
PACKAGE_LOGGER_LEVEL = logging.DEBUG
# The default stderr handler renders INFO and above, so per-image DEBUG lines reach
# only caller-configured handlers and never flood a terminal.
HANDLER_LEVEL = logging.INFO

# Bar labels and units come from the specification's per-pass wording.
PASS1_BAR_DESCRIPTION = "Pass 1"
PASS1_BAR_UNIT = "img"
PASS2_BAR_DESCRIPTION = "Pass 2"
PASS2_BAR_UNIT = "frame"

# A fresh bar has counted nothing yet; one step is one candidate file in Pass 1 and
# one Video Frame in Pass 2.
INITIAL_STEP_COUNT = 0
DEFAULT_ADVANCE_STEPS = 1


@dataclasses.dataclass(slots=True)
class _BarCounter:
    """Count the progress bars rendering right now so log lines can defer to them."""

    count: int = 0


@dataclasses.dataclass(frozen=True, slots=True)
class _BarSpec:
    """Describe one progress bar before it is rendered."""

    description: str
    unit: str
    total: int
    leave: bool


class ProgressBarHandle:
    """Advance one progress bar while tracking its accounting fields without a terminal."""

    def __init__(
        self,
        spec: _BarSpec,
        tqdm_bar: "tqdm.tqdm[typing.Never] | None",
        session: "CliLoggingSession | None",
    ) -> None:
        self._spec = spec
        self._tqdm_bar = tqdm_bar
        self._session = session
        self._completed = INITIAL_STEP_COUNT
        self._total = spec.total

    def __enter__(self) -> "ProgressBarHandle":
        if self._tqdm_bar is not None and self._session is not None:
            self._session._begin_active_bar()
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        if self._tqdm_bar is None:
            return
        try:
            self._tqdm_bar.close()
        finally:
            # A broken terminal must not strand the active-bar count, because every
            # later diagnostic line would keep deferring to a bar that is gone.
            if self._session is not None:
                self._session._end_active_bar()

    @property
    def completed(self) -> int:
        """Return the cumulative steps advanced so far."""
        return self._completed

    @property
    def total(self) -> int:
        """Return the planned step count the bar was opened with or reconciled to."""
        return self._total

    @property
    def leave(self) -> bool:
        """Report whether the finished bar keeps its line on screen."""
        return self._spec.leave

    def advance(self, steps: int = DEFAULT_ADVANCE_STEPS) -> None:
        """Count `steps` finished units and move the rendered bar when it is enabled."""
        self._completed += steps
        if self._tqdm_bar is not None:
            self._tqdm_bar.update(steps)

    def set_total(self, new_total: int) -> None:
        """Replace the planned total and re-render the bar when it is enabled."""
        self._total = new_total
        if self._tqdm_bar is not None:
            self._tqdm_bar.total = new_total
            self._tqdm_bar.refresh()


class ProgressController:
    """Open the per-pass progress bars, or account for them without a terminal."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        stderr: typing.TextIO | None = None,
        session: "CliLoggingSession | None" = None,
    ) -> None:
        self._enabled = enabled
        self._stderr = sys.stderr if stderr is None else stderr
        self._session = session
        self._opened_bars: list[ProgressBarHandle] = []

    @property
    def enabled(self) -> bool:
        """Report whether this controller renders bars on stderr."""
        return self._enabled

    @property
    def opened_bars(self) -> tuple[ProgressBarHandle, ...]:
        """Return the handles opened through this controller in opening order."""
        return tuple(self._opened_bars)

    @contextlib.contextmanager
    def open_pass1_bar(
        self,
        total: int,
        *,
        leave: bool,
    ) -> collections.abc.Iterator[ProgressBarHandle]:
        """Render the Pass 1 bar over `total` candidate files."""
        spec = _BarSpec(
            description=PASS1_BAR_DESCRIPTION,
            unit=PASS1_BAR_UNIT,
            total=total,
            leave=leave,
        )
        with self._open_bar(spec) as handle:
            yield handle

    @contextlib.contextmanager
    def open_pass2_bar(self, total: int) -> collections.abc.Iterator[ProgressBarHandle]:
        """Render the Pass 2 bar over `total` planned Video Frames."""
        spec = _BarSpec(
            description=PASS2_BAR_DESCRIPTION,
            unit=PASS2_BAR_UNIT,
            total=total,
            # Pass 2 reconciles its total to the emitted frames and always ends at
            # 100%, so its finished line stays visible.
            leave=True,
        )
        with self._open_bar(spec) as handle:
            yield handle

    @contextlib.contextmanager
    def _open_bar(self, spec: _BarSpec) -> collections.abc.Iterator[ProgressBarHandle]:
        tqdm_bar: tqdm.tqdm[typing.Never] | None = None
        if self._enabled:
            tqdm_bar = tqdm.tqdm(
                total=spec.total,
                desc=spec.description,
                unit=spec.unit,
                file=self._stderr,
                leave=spec.leave,
            )
        handle = ProgressBarHandle(spec=spec, tqdm_bar=tqdm_bar, session=self._session)
        self._opened_bars.append(handle)
        with handle:
            yield handle


@dataclasses.dataclass(frozen=True, slots=True)
class CliLoggingSession:
    """Describe one CLI logging boundary and build its progress controller."""

    target_stderr: typing.TextIO
    progress_allowed: bool
    _bar_counter: _BarCounter

    @property
    def active_bar_count(self) -> int:
        """Return how many progress bars of this session are rendering right now."""
        return self._bar_counter.count

    def build_progress_controller(self, *, no_progress: bool) -> ProgressController:
        """Build the controller that honours `--no-progress` and the current stream."""
        return ProgressController(
            enabled=(not no_progress) and self.progress_allowed,
            stderr=self.target_stderr,
            session=self,
        )

    def _begin_active_bar(self) -> None:
        self._bar_counter.count += 1

    def _end_active_bar(self) -> None:
        self._bar_counter.count -= 1


class _StderrLogHandler(logging.StreamHandler[typing.TextIO]):
    """Render diagnostics on stderr and defer to a rendering progress bar."""

    def __init__(self, target_stderr: typing.TextIO, bar_counter: _BarCounter) -> None:
        super().__init__(target_stderr)
        self._bar_counter = bar_counter

    def emit(self, record: logging.LogRecord) -> None:
        """Write through `tqdm.write` while a bar renders so the two never collide."""
        message = self.format(record)
        if self._bar_counter.count > 0:
            tqdm.tqdm.write(message, file=self.stream)
            return
        self.stream.write(f"{message}{self.terminator}")
        self.flush()


def _has_caller_handlers(package_logger: logging.Logger) -> bool:
    """Report whether the caller attached a handler the CLI must not override."""
    return any(
        not isinstance(candidate_handler, _StderrLogHandler)
        for candidate_handler in package_logger.handlers
    )


@contextlib.contextmanager
def configure_cli_logging(
    *,
    stderr: typing.TextIO | None = None,
) -> collections.abc.Iterator[CliLoggingSession]:
    """Own the package logger and its stderr diagnostics for one CLI invocation.

    Args:
        stderr: Diagnostic stream, defaulting to `sys.stderr`.

    Yields:
        The session stating whether progress bars may render on `stderr`.
    """
    target_stderr = sys.stderr if stderr is None else stderr
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    if _has_caller_handlers(package_logger):
        # A caller owns the package logger; overriding its level, handlers, or
        # propagation would break the caller's own diagnostics.
        yield CliLoggingSession(
            target_stderr=target_stderr,
            progress_allowed=False,
            _bar_counter=_BarCounter(),
        )
        return
    saved_level = package_logger.level
    saved_propagate = package_logger.propagate
    bar_counter = _BarCounter()
    stderr_handler = _StderrLogHandler(target_stderr, bar_counter)
    stderr_handler.setLevel(HANDLER_LEVEL)
    stderr_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    package_logger.setLevel(PACKAGE_LOGGER_LEVEL)
    package_logger.addHandler(stderr_handler)
    package_logger.propagate = False
    try:
        yield CliLoggingSession(
            target_stderr=target_stderr,
            progress_allowed=target_stderr.isatty(),
            _bar_counter=bar_counter,
        )
    finally:
        # A later in-process invocation or a `pytest` `caplog` case must not inherit
        # this handler, its level, or a silenced propagation.
        package_logger.removeHandler(stderr_handler)
        package_logger.setLevel(saved_level)
        package_logger.propagate = saved_propagate
