"""Verify the top-level CLI entry point wiring, stream routing, and exit codes."""

import logging
import pathlib
import sys
import types
import typing

import PIL.ExifTags
import PIL.Image
import pytest

from i2v import cli
from i2v._errors import CliValidationError, EncodingError
from i2v._models import EncodingConfig, FrameDimensions, OutputConfig, RenderConfig, ScanConfig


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


def _raise_configured_error(error: BaseException) -> typing.NoReturn:
    """Raise the case's error from a patched collaborator."""
    raise error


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
    monkeypatch.setattr(cli, "verify_ffmpeg_available", lambda: pathlib.Path("ffmpeg"))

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

    def _raise_missing_ffmpeg() -> pathlib.Path:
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
    monkeypatch.setattr(cli, "verify_ffmpeg_available", lambda: pathlib.Path("ffmpeg"))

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
    monkeypatch.setattr(cli, "verify_ffmpeg_available", lambda: pathlib.Path("ffmpeg"))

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
    monkeypatch.setattr(cli, "verify_ffmpeg_available", lambda: pathlib.Path("ffmpeg"))
    monkeypatch.setattr(cli, "run_pass1", lambda _config: _raise_configured_error(raised_error))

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
) -> None:
    config = RenderConfig(
        scan=ScanConfig(input_dir=tmp_path),
        output=OutputConfig(output_path=output_path),
    )

    with pytest.raises(CliValidationError) as error_info:
        cli._require_output_path(config)

    assert error_info.value.exit_code == expected_exit_code
    assert str(error_info.value) == expected_message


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
