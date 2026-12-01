"""Verify the top-level CLI entry point wiring, stream routing, and exit codes."""

import collections.abc
import logging
import pathlib
import sys
import types
import typing

import PIL.ExifTags
import PIL.Image
import pytest

from i2v import _pass1, cli
from i2v._errors import CliValidationError, EncodingError
from i2v._models import (
    CadenceAnalysis,
    DimensionPlan,
    EncodingConfig,
    ExposurePlan,
    FrameDimensions,
    OutputConfig,
    RenderConfig,
    ScanConfig,
    SequencePlan,
    VideoCodec,
)
from i2v._progress import ProgressController

# The package logger the CLI boundary owns; spelled out so a production rename cannot
# quietly move the boundary these assertions inspect.
PACKAGE_LOGGER_NAME = "i2v"
# An untouched package logger carries no handler, no explicit level, and propagates to the
# root logger, so restore assertions compare against this baseline instead of whatever
# ambient state an earlier in-process invocation left behind.
PRISTINE_PACKAGE_LOGGER_LEVEL = logging.NOTSET
PRISTINE_PACKAGE_LOGGER_PROPAGATE = True


class _CapturingFrameSink:
    """Stand in for the encoder sink, recording payloads and optionally failing on exit."""

    def __init__(self, exit_error: BaseException | None = None) -> None:
        self.payloads: list[bytes] = []
        self._exit_error = exit_error

    def __call__(
        self,
        output_path: pathlib.Path,
        encoding_config: EncodingConfig,
        target_dimensions: FrameDimensions,
    ) -> "_CapturingFrameSink":
        return self

    def __enter__(self) -> "_CapturingFrameSink":
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception_value: BaseException | None,
        traceback: types.TracebackType | None,
    ) -> None:
        if self._exit_error is not None:
            raise self._exit_error

    def write_rgb24_frame(self, frame_bytes: bytes) -> None:
        """Record one raw rgb24 payload instead of piping it to ffmpeg."""
        self.payloads.append(frame_bytes)


def _raise_unexpected_call(*arguments: object, **keyword_arguments: object) -> typing.NoReturn:
    """Fail the test when the CLI reaches a collaborator the case proves unreachable."""
    raise AssertionError("collaborator must not be called")


def _report_ffmpeg_available(_codec: VideoCodec | None = None) -> pathlib.Path:
    """Stand in for the encoder pre-flight and report a usable ffmpeg."""
    return pathlib.Path("ffmpeg")


class _RecordingLogHandler(logging.Handler):
    """Capture emitted records instead of rendering them to a stream."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        """Keep one record so a case can inspect its level and message."""
        self.records.append(record)


class _RecordingTtyStderr:
    """Stand in for an interactive stderr that records every character written."""

    def __init__(self) -> None:
        self.written_text = ""

    def write(self, text: str) -> int:
        """Append the written text and report its length."""
        self.written_text += text
        return len(text)

    def flush(self) -> None:
        """Accept a flush; nothing is buffered."""

    def isatty(self) -> bool:
        """Claim to be an interactive terminal so progress bars may render."""
        return True


@pytest.fixture
def pristine_package_logger() -> collections.abc.Iterator[logging.Logger]:
    """Reset the package logger to its pristine state and restore the caller's state."""
    package_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    saved_handlers = list(package_logger.handlers)
    saved_level = package_logger.level
    saved_propagate = package_logger.propagate
    package_logger.handlers = []
    package_logger.setLevel(PRISTINE_PACKAGE_LOGGER_LEVEL)
    package_logger.propagate = PRISTINE_PACKAGE_LOGGER_PROPAGATE
    try:
        yield package_logger
    finally:
        package_logger.handlers = saved_handlers
        package_logger.setLevel(saved_level)
        package_logger.propagate = saved_propagate


def _assert_pristine_package_logger(package_logger: logging.Logger) -> None:
    """Assert the CLI left the package logger exactly as it found it."""
    assert list(package_logger.handlers) == []
    assert package_logger.level == PRISTINE_PACKAGE_LOGGER_LEVEL
    assert package_logger.propagate == PRISTINE_PACKAGE_LOGGER_PROPAGATE


@pytest.mark.parametrize(
    ("image_files", "extra_arguments"),
    [
        pytest.param(
            (
                ("IMG_0001.JPG", "2024:05:01 08:00:00"),
                ("IMG_0002.JPG", "2024:05:01 08:10:00"),
                ("IMG_0003.JPG", "2024:05:01 08:20:00"),
            ),
            ("--dry-run",),
            id="three-image-sequence",
        ),
        pytest.param(
            (
                ("IMG_0001.JPG", "2024:05:01 08:00:00"),
                ("IMG_0002.JPG", "2024:05:01 09:00:00"),
            ),
            ("--dry-run", "--cadence", "10m"),
            id="two-image-sequence-with-gap-slates",
        ),
    ],
)
def test_dry_run_prints_summary_and_never_touches_ffmpeg(
    image_files: tuple[tuple[str, str], ...],
    extra_arguments: tuple[str, ...],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for file_name, timestamp_text in image_files:
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    monkeypatch.setattr(cli, "open_ffmpeg_frame_sink", _raise_unexpected_call)
    monkeypatch.setattr(cli, "verify_ffmpeg_available", _raise_unexpected_call)

    exit_code = cli.main([str(input_dir), *extra_arguments])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Image Sequence: " in captured.out
    assert "Total Video Frames: " in captured.out
    assert captured.out.endswith("\n")
    assert not captured.out.endswith("\n\n")
    assert captured.err == ""
    assert list(tmp_path.rglob("*.mp4")) == []


@pytest.mark.parametrize(
    ("image_files", "output_file_name", "expected_payload_count", "expected_payload_length"),
    [
        pytest.param(
            (
                ("IMG_0001.JPG", "2024:05:01 08:00:00"),
                ("IMG_0002.JPG", "2024:05:01 08:10:00"),
                ("IMG_0003.JPG", "2024:05:01 08:20:00"),
            ),
            "timelapse.mp4",
            3,
            40 * 30 * 3,
            id="three-image-h264-encode",
        ),
    ],
)
def test_encoding_streams_every_frame_through_the_sink(
    image_files: tuple[tuple[str, str], ...],
    output_file_name: str,
    expected_payload_count: int,
    expected_payload_length: int,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for file_name, timestamp_text in image_files:
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    output_path = tmp_path / output_file_name
    capturing_sink = _CapturingFrameSink()
    monkeypatch.setattr(cli, "open_ffmpeg_frame_sink", capturing_sink)
    monkeypatch.setattr(cli, "verify_ffmpeg_available", _report_ffmpeg_available)

    exit_code = cli.main([str(input_dir), "-o", str(output_path)])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert len(capturing_sink.payloads) == expected_payload_count
    assert len(capturing_sink.payloads[0]) == expected_payload_length
    assert "Image Sequence: 3 Source Images, 0 skipped" in captured.out
    assert "Total Video Frames: 3" in captured.out
    assert "Image Sequence: " not in captured.err
    assert "Encoded 3 Video Frames (3 source, 0 gap slate, 0 skipped)" in captured.err


@pytest.mark.parametrize(
    ("output_file_name", "expected_stderr_fragment"),
    [
        pytest.param("timelapse.mp4", "ffmpeg executable not found", id="missing-ffmpeg"),
    ],
)
def test_missing_ffmpeg_fails_before_pass1(
    output_file_name: str,
    expected_stderr_fragment: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()

    def _raise_missing_ffmpeg(_codec: VideoCodec | None = None) -> pathlib.Path:
        raise EncodingError("ffmpeg executable not found")

    monkeypatch.setattr(cli, "verify_ffmpeg_available", _raise_missing_ffmpeg)
    monkeypatch.setattr(cli, "run_pass1", _raise_unexpected_call)

    exit_code = cli.main([str(input_dir), "-o", str(tmp_path / output_file_name)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert expected_stderr_fragment in captured.err
    assert captured.out == ""


@pytest.mark.parametrize(
    ("missing_directory_name", "expected_stderr_fragment"),
    [
        pytest.param(
            "absent-input",
            "input directory does not exist",
            id="nonexistent-input-directory",
        ),
    ],
)
def test_parser_usage_error_exits_with_two(
    missing_directory_name: str,
    expected_stderr_fragment: str,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = cli.main(
        [str(tmp_path / missing_directory_name), "-o", str(tmp_path / "timelapse.mp4")]
    )

    captured = capsys.readouterr()
    assert exit_code == 2
    assert expected_stderr_fragment in captured.err
    assert captured.out == ""
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("corrupt_file_name", "valid_file_names"),
    [
        pytest.param("IMG_0001.JPG", ("IMG_0002.JPG",), id="corrupt-image-without-skip"),
    ],
)
def test_invalid_image_exits_with_one_and_names_the_path(
    corrupt_file_name: str,
    valid_file_names: tuple[str, ...],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    corrupt_path = input_dir / corrupt_file_name
    corrupt_path.write_bytes(b"this is not a decodable image")
    for file_name in valid_file_names:
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 08:10:00"}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())

    exit_code = cli.main([str(input_dir), "-o", str(tmp_path / "timelapse.mp4")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert str(corrupt_path) in captured.err
    assert "Image Sequence: " not in captured.out
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("single_file_name", "expected_stderr_fragment"),
    [
        pytest.param(
            "IMG_0001.JPG",
            "at least 2 valid Source Images are required, received 1",
            id="single-valid-image",
        ),
    ],
)
def test_insufficient_sequence_exits_with_one(
    single_file_name: str,
    expected_stderr_fragment: str,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 08:00:00"}
    image.save(input_dir / single_file_name, format="JPEG", exif=exif.tobytes())

    exit_code = cli.main([str(input_dir), "-o", str(tmp_path / "timelapse.mp4")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert expected_stderr_fragment in captured.err
    assert "Image Sequence: " not in captured.out


@pytest.mark.parametrize(
    ("image_file_names", "expected_stderr_fragment"),
    [
        pytest.param(
            ("IMG_0001.JPG", "IMG_0002.JPG"),
            "ffmpeg encode failed with exit status 1",
            id="encoder-fails-on-sink-exit",
        ),
    ],
)
def test_encoding_error_from_the_sink_block_exits_with_one(
    image_file_names: tuple[str, ...],
    expected_stderr_fragment: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for index, file_name in enumerate(image_file_names):
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: f"2024:05:01 08:{index * 10:02d}:00"}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    failing_sink = _CapturingFrameSink(EncodingError("ffmpeg encode failed with exit status 1"))
    monkeypatch.setattr(cli, "open_ffmpeg_frame_sink", failing_sink)
    monkeypatch.setattr(cli, "verify_ffmpeg_available", _report_ffmpeg_available)

    exit_code = cli.main([str(input_dir), "-o", str(tmp_path / "timelapse.mp4")])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert expected_stderr_fragment in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("corrupt_file_name", "valid_file_names", "expected_stdout_fragment"),
    [
        pytest.param(
            "IMG_0002.JPG",
            ("IMG_0001.JPG", "IMG_0003.JPG"),
            "Image Sequence: 2 Source Images, 1 skipped",
            id="one-corrupt-image-skipped",
        ),
    ],
)
def test_skip_invalid_reports_the_skipped_count(
    corrupt_file_name: str,
    valid_file_names: tuple[str, ...],
    expected_stdout_fragment: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    (input_dir / corrupt_file_name).write_bytes(b"this is not a decodable image")
    for index, file_name in enumerate(valid_file_names):
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: f"2024:05:01 08:{index * 20:02d}:00"}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    capturing_sink = _CapturingFrameSink()
    monkeypatch.setattr(cli, "open_ffmpeg_frame_sink", capturing_sink)
    monkeypatch.setattr(cli, "verify_ffmpeg_available", _report_ffmpeg_available)

    exit_code = cli.main([str(input_dir), "--skip-invalid", "-o", str(tmp_path / "timelapse.mp4")])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert expected_stdout_fragment in captured.out


@pytest.mark.parametrize(
    ("english_fragment", "german_fragment"),
    [
        pytest.param(
            "Wed 2024-05-01 08:00",
            "Mi 01.05.2024 08:00",
            id="weekday-and-date-order",
        ),
    ],
)
def test_english_and_german_dry_runs_produce_different_summaries(
    english_fragment: str,
    german_fragment: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for file_name, timestamp_text in (
        ("IMG_0001.JPG", "2024:05:01 08:00:00"),
        ("IMG_0002.JPG", "2024:05:01 08:10:00"),
    ):
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    monkeypatch.setattr(cli, "open_ffmpeg_frame_sink", _raise_unexpected_call)
    monkeypatch.setattr(cli, "verify_ffmpeg_available", _raise_unexpected_call)

    english_exit_code = cli.main([str(input_dir), "--dry-run", "--lang", "en"])
    english_capture = capsys.readouterr()
    german_exit_code = cli.main([str(input_dir), "--dry-run", "--lang", "de"])
    german_capture = capsys.readouterr()

    assert english_exit_code == 0
    assert german_exit_code == 0
    assert english_fragment in english_capture.out
    assert german_fragment in german_capture.out
    assert english_capture.out != german_capture.out


@pytest.mark.parametrize(
    ("raised_error", "expected_error_type"),
    [
        pytest.param(
            RuntimeError("unexpected pipeline failure"),
            RuntimeError,
            id="runtime-error",
        ),
        pytest.param(KeyboardInterrupt(), KeyboardInterrupt, id="keyboard-interrupt"),
    ],
)
def test_unexpected_errors_propagate_out_of_main(
    raised_error: BaseException,
    expected_error_type: type[BaseException],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    monkeypatch.setattr(cli, "verify_ffmpeg_available", _report_ffmpeg_available)

    def _raise_during_pass1(
        _config: RenderConfig,
        *,
        progress: ProgressController | None = None,
    ) -> typing.NoReturn:
        """Raise the case's error instead of scanning the input."""
        raise raised_error

    monkeypatch.setattr(cli, "run_pass1", _raise_during_pass1)

    with pytest.raises(expected_error_type):
        cli.main([str(input_dir), "-o", str(tmp_path / "timelapse.mp4")])


@pytest.mark.parametrize(
    ("output_path", "expected_exit_code", "expected_message"),
    [
        pytest.param(
            None,
            2,
            "encoding requires an output path, but the render configuration declares none",
            id="configuration-without-output-path",
        ),
    ],
)
def test_encoding_guard_rejects_a_configuration_without_output_path(
    output_path: pathlib.Path | None,
    expected_exit_code: int,
    expected_message: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = RenderConfig(
        scan=ScanConfig(input_dir=tmp_path),
        output=OutputConfig(output_path=output_path),
    )
    plan = SequencePlan(
        sorted_records=(),
        skipped_invalid_count=0,
        cadence_analysis=CadenceAnalysis(
            capture_cadence=None,
            cadence_is_configured=False,
            temporal_gaps=(),
        ),
        dimension_plan=DimensionPlan(
            output_dimensions=FrameDimensions(width=100, height=100),
            dominant_aspect_ratio=1.0,
            target_aspect_ratio=1.0,
            mismatched_indices=frozenset(),
        ),
        exposure_plan=ExposurePlan(
            enabled=False,
            reference_exposure_ev=None,
            frame_ev_shifts=(),
            frame_gains=(),
            missing_exposure_count=0,
            clamped_frame_count=0,
            assumed_fixed_aperture=False,
        ),
        slate_frames_per_gap=0,
        total_video_frames=0,
        playback_duration_seconds=0.0,
    )
    monkeypatch.setattr(cli, "open_ffmpeg_frame_sink", _raise_unexpected_call)

    with pytest.raises(CliValidationError) as error_info:
        cli._encode_plan(plan, config, ProgressController())

    assert error_info.value.exit_code == expected_exit_code
    assert str(error_info.value) == expected_message


def test_caller_debug_handler_receives_per_image_debug_and_one_warning_summary(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pristine_package_logger: logging.Logger,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    (input_dir / "IMG_0002.JPG").write_bytes(b"this is not a decodable image")
    for file_name, timestamp_text in (
        ("IMG_0001.JPG", "2024:05:01 08:00:00"),
        ("IMG_0003.JPG", "2024:05:01 08:20:00"),
    ):
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    package_logger = pristine_package_logger
    caller_handler = _RecordingLogHandler()
    package_logger.addHandler(caller_handler)
    package_logger.setLevel(logging.DEBUG)
    handlers_before = list(package_logger.handlers)
    recording_tty = _RecordingTtyStderr()
    monkeypatch.setattr(sys, "stderr", recording_tty)
    try:
        exit_code = cli.main([str(input_dir), "--skip-invalid", "--dry-run"])
        handlers_after = list(package_logger.handlers)
        propagate_after = package_logger.propagate
    finally:
        package_logger.removeHandler(caller_handler)

    captured = capsys.readouterr()
    debug_messages = [
        record.getMessage() for record in caller_handler.records if record.levelno == logging.DEBUG
    ]
    warning_messages = [
        record.getMessage()
        for record in caller_handler.records
        if record.levelno == logging.WARNING
    ]
    assert exit_code == 0
    assert "Image Sequence: 2 Source Images, 1 skipped" in captured.out
    assert any("IMG_0002.JPG" in message for message in debug_messages)
    # One aggregate per run, so a duplicated summary warning has to fail this case.
    assert len(warning_messages) == 1
    assert warning_messages[0].startswith("Skipped invalid Source Images: 1")
    # The caller owns the logger, so its level and propagation survive untouched.
    assert package_logger.level == logging.DEBUG
    assert handlers_after == handlers_before
    assert propagate_after == PRISTINE_PACKAGE_LOGGER_PROPAGATE
    # `sys.stderr` is swapped, so this recording stream, not `capsys`, is the stderr oracle.
    assert recording_tty.written_text == ""


def test_dry_run_restores_the_package_logger_state(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    pristine_package_logger: logging.Logger,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for file_name, timestamp_text in (
        ("IMG_0001.JPG", "2024:05:01 08:00:00"),
        ("IMG_0002.JPG", "2024:05:01 08:10:00"),
    ):
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())

    exit_code = cli.main([str(input_dir), "--dry-run"])

    capsys.readouterr()
    assert exit_code == 0
    _assert_pristine_package_logger(pristine_package_logger)


def test_failed_run_restores_the_package_logger_state(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
    pristine_package_logger: logging.Logger,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 08:00:00"}
    image.save(input_dir / "IMG_0001.JPG", format="JPEG", exif=exif.tobytes())

    exit_code = cli.main([str(input_dir), "-o", str(tmp_path / "timelapse.mp4")])

    capsys.readouterr()
    assert exit_code == 1
    _assert_pristine_package_logger(pristine_package_logger)


def test_repeated_invocations_never_accumulate_logger_state(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    pristine_package_logger: logging.Logger,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for file_name, timestamp_text in (
        ("IMG_0001.JPG", "2024:05:01 08:00:00"),
        ("IMG_0002.JPG", "2024:05:01 08:10:00"),
    ):
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    monkeypatch.setattr(cli, "open_ffmpeg_frame_sink", _CapturingFrameSink())
    monkeypatch.setattr(cli, "verify_ffmpeg_available", _report_ffmpeg_available)
    sequence_path = str(tmp_path / "sequence.mp4")
    # Four sequential invocations in one process, a usage failure among them: a logger or
    # handler leak would pile up on every later call rather than on a single run.
    invocations = (
        ([str(input_dir), "--dry-run"], 0),
        ([str(input_dir), "-o", sequence_path], 0),
        ([str(tmp_path / "absent-input"), "-o", sequence_path], 2),
        ([str(input_dir), "--dry-run"], 0),
    )

    for arguments, expected_exit_code in invocations:
        assert cli.main(arguments) == expected_exit_code
        capsys.readouterr()
        _assert_pristine_package_logger(pristine_package_logger)


@pytest.mark.parametrize(
    ("codec_argument", "expected_codec"),
    [
        pytest.param("h264", VideoCodec.H264, id="h264"),
        pytest.param("h265", VideoCodec.H265, id="h265"),
    ],
)
def test_codec_preflight_runs_before_pass1_with_the_configured_codec(
    codec_argument: str,
    expected_codec: VideoCodec,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for file_name, timestamp_text in (
        ("IMG_0001.JPG", "2024:05:01 08:00:00"),
        ("IMG_0002.JPG", "2024:05:01 08:10:00"),
    ):
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    capturing_sink = _CapturingFrameSink()
    call_order: list[str] = []

    def _record_verify(codec: VideoCodec | None = None) -> pathlib.Path:
        call_order.append(f"verify:{codec}")
        return pathlib.Path("ffmpeg")

    def _record_run_pass1(
        config: RenderConfig,
        *,
        progress: ProgressController | None = None,
    ) -> SequencePlan:
        call_order.append("pass1")
        return _pass1.run_pass1(config, progress=progress)

    monkeypatch.setattr(cli, "open_ffmpeg_frame_sink", capturing_sink)
    monkeypatch.setattr(cli, "verify_ffmpeg_available", _record_verify)
    monkeypatch.setattr(cli, "run_pass1", _record_run_pass1)

    exit_code = cli.main(
        [str(input_dir), "-o", str(tmp_path / "timelapse.mp4"), "--codec", codec_argument]
    )

    capsys.readouterr()
    assert exit_code == 0
    assert call_order == [f"verify:{expected_codec}", "pass1"]


@pytest.mark.parametrize(
    ("extra_arguments", "expect_progress_bytes"),
    [
        pytest.param(("--dry-run",), True, id="interactive-stderr-renders-pass1-bar"),
        pytest.param(
            ("--dry-run", "--no-progress"),
            False,
            id="no-progress-suppresses-bars",
        ),
    ],
)
def test_dry_run_bars_follow_the_interactive_stderr_and_no_progress(
    extra_arguments: tuple[str, ...],
    expect_progress_bytes: bool,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for file_name, timestamp_text in (
        ("IMG_0001.JPG", "2024:05:01 08:00:00"),
        ("IMG_0002.JPG", "2024:05:01 08:10:00"),
    ):
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    recording_tty = _RecordingTtyStderr()
    monkeypatch.setattr(sys, "stderr", recording_tty)

    exit_code = cli.main([str(input_dir), *extra_arguments])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Image Sequence: " in captured.out
    # `sys.stderr` is swapped, so the recording stream, not `capsys`, is the stderr oracle.
    assert "Image Sequence: " not in recording_tty.written_text
    if expect_progress_bytes:
        assert "Pass 1" in recording_tty.written_text
        assert "\r" in recording_tty.written_text
    else:
        # `--no-progress` must emit zero bytes of progress output, not merely omit a label.
        assert recording_tty.written_text == ""


def test_full_encode_renders_both_pass_bars_and_the_encode_line_on_an_interactive_stderr(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for file_name, timestamp_text in (
        ("IMG_0001.JPG", "2024:05:01 08:00:00"),
        ("IMG_0002.JPG", "2024:05:01 08:10:00"),
        ("IMG_0003.JPG", "2024:05:01 08:20:00"),
    ):
        image = PIL.Image.new("RGB", (40, 30), (10, 20, 30))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(input_dir / file_name, format="JPEG", exif=exif.tobytes())
    capturing_sink = _CapturingFrameSink()
    monkeypatch.setattr(cli, "open_ffmpeg_frame_sink", capturing_sink)
    monkeypatch.setattr(cli, "verify_ffmpeg_available", _report_ffmpeg_available)
    recording_tty = _RecordingTtyStderr()
    monkeypatch.setattr(sys, "stderr", recording_tty)

    exit_code = cli.main([str(input_dir), "-o", str(tmp_path / "timelapse.mp4")])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Image Sequence: 3 Source Images, 0 skipped" in captured.out
    # `sys.stderr` is swapped, so the recording stream, not `capsys`, is the stderr oracle.
    assert "Image Sequence: " not in recording_tty.written_text
    assert "Pass 1" in recording_tty.written_text
    assert "Pass 2" in recording_tty.written_text
    assert "Encoded 3 Video Frames (3 source, 0 gap slate, 0 skipped)" in recording_tty.written_text
    # Exactly one rendered INFO line: a duplicated handler or a doubled write has to fail.
    assert recording_tty.written_text.count("Encoded 3 Video Frames") == 1


@pytest.mark.parametrize(
    "expected_diagnostic",
    [
        pytest.param("input directory does not exist", id="usage-error-diagnostic"),
    ],
)
def test_root_configured_caller_receives_one_diagnostic_line(
    expected_diagnostic: str,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root_logger = logging.getLogger()
    root_handler = logging.StreamHandler(sys.stderr)
    root_logger.addHandler(root_handler)
    try:
        exit_code = cli.main(
            [str(tmp_path / "absent-input"), "-o", str(tmp_path / "timelapse.mp4")]
        )
    finally:
        root_logger.removeHandler(root_handler)

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.err.count(expected_diagnostic) == 1
