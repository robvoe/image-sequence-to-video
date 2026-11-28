"""Verify the ffmpeg command builder and the atomic streaming frame sink."""

import os
import pathlib
import shutil
import threading

import pytest

from i2v._encoder import (
    build_ffmpeg_command,
    open_ffmpeg_frame_sink,
    verify_ffmpeg_available,
)
from i2v._errors import EncodingError
from i2v._models import EncodingConfig, FrameDimensions, VideoCodec


@pytest.mark.parametrize(
    (
        "ffmpeg_executable",
        "encoding_config",
        "target_dimensions",
        "destination_path",
        "expected_command",
    ),
    [
        pytest.param(
            pathlib.Path("/opt/homebrew/bin/ffmpeg"),
            EncodingConfig(),
            FrameDimensions(width=1280, height=720),
            pathlib.Path("/videos/time-lapse.mp4"),
            [
                "/opt/homebrew/bin/ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                "1280x720",
                "-framerate",
                "10",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                "/videos/time-lapse.mp4",
            ],
            id="h264-default-crf",
        ),
        pytest.param(
            pathlib.Path("/usr/bin/ffmpeg"),
            EncodingConfig(fps=10.0, codec=VideoCodec.H265, crf=28),
            FrameDimensions(width=1280, height=720),
            pathlib.Path("/videos/time-lapse.mp4"),
            [
                "/usr/bin/ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                "1280x720",
                "-framerate",
                "10",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx265",
                "-crf",
                "28",
                "-tag:v",
                "hvc1",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                "/videos/time-lapse.mp4",
            ],
            id="h265-default-crf-with-hvc1-tag",
        ),
        pytest.param(
            pathlib.Path("/opt/homebrew/bin/ffmpeg"),
            EncodingConfig(fps=10.0, codec=VideoCodec.H264, crf=18),
            FrameDimensions(width=1280, height=720),
            pathlib.Path("/videos/time-lapse.mp4"),
            [
                "/opt/homebrew/bin/ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                "1280x720",
                "-framerate",
                "10",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                "/videos/time-lapse.mp4",
            ],
            id="h264-explicit-crf-override",
        ),
        pytest.param(
            pathlib.Path("/opt/homebrew/bin/ffmpeg"),
            EncodingConfig(fps=29.97, codec=VideoCodec.H264, crf=23),
            FrameDimensions(width=1920, height=1080),
            pathlib.Path("/videos/time-lapse.mp4"),
            [
                "/opt/homebrew/bin/ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                "1920x1080",
                "-framerate",
                "29.97",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                "/videos/time-lapse.mp4",
            ],
            id="fractional-frame-rate",
        ),
        pytest.param(
            pathlib.Path("/opt/homebrew/bin/ffmpeg"),
            EncodingConfig(fps=24.0, codec=VideoCodec.H265, crf=32),
            FrameDimensions(width=4032, height=3024),
            pathlib.Path("/videos/time-lapse.mp4"),
            [
                "/opt/homebrew/bin/ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                "4032x3024",
                "-framerate",
                "24",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx265",
                "-crf",
                "32",
                "-tag:v",
                "hvc1",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                "/videos/time-lapse.mp4",
            ],
            id="explicit-odd-dimensions",
        ),
        pytest.param(
            pathlib.Path("/opt/homebrew/bin/ffmpeg"),
            EncodingConfig(),
            FrameDimensions(width=1280, height=720),
            pathlib.Path("/videos/summer holiday 2026.mp4"),
            [
                "/opt/homebrew/bin/ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                "1280x720",
                "-framerate",
                "10",
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-f",
                "mp4",
                "/videos/summer holiday 2026.mp4",
            ],
            id="destination-as-final-element",
        ),
    ],
)
def test_build_ffmpeg_command_emits_the_exact_argument_vector(
    ffmpeg_executable: pathlib.Path,
    encoding_config: EncodingConfig,
    target_dimensions: FrameDimensions,
    destination_path: pathlib.Path,
    expected_command: list[str],
) -> None:
    command = build_ffmpeg_command(
        ffmpeg_executable,
        encoding_config,
        target_dimensions,
        destination_path,
    )

    assert command == expected_command


@pytest.mark.parametrize(
    ("destination_path", "expected_final_element"),
    [
        pytest.param(
            pathlib.Path("/videos/summer holiday 2026.mp4"),
            "/videos/summer holiday 2026.mp4",
            id="destination-with-a-space",
        ),
        pytest.param(
            pathlib.Path("/videos/out; rm -rf ~.mp4"),
            "/videos/out; rm -rf ~.mp4",
            id="destination-with-shell-metacharacters",
        ),
    ],
)
def test_build_ffmpeg_command_passes_the_destination_as_an_unquoted_argument(
    destination_path: pathlib.Path,
    expected_final_element: str,
) -> None:
    command = build_ffmpeg_command(
        pathlib.Path("/opt/homebrew/bin/ffmpeg"),
        EncodingConfig(),
        FrameDimensions(width=1280, height=720),
        destination_path,
    )

    assert command[-1] == expected_final_element
    assert command[-2] == "mp4"
    assert command[-3] == "-f"
    assert command.count(expected_final_element) == 1


def test_verify_ffmpeg_available_returns_the_located_executable_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    looked_up_names: list[str] = []

    def locate_executable(executable_name: str) -> str:
        looked_up_names.append(executable_name)
        return "/opt/homebrew/bin/ffmpeg"

    monkeypatch.setattr(shutil, "which", locate_executable)

    executable_path = verify_ffmpeg_available()

    assert executable_path == pathlib.Path("/opt/homebrew/bin/ffmpeg")
    assert looked_up_names == ["ffmpeg"]


# Environment-dependent smoke check: this host provides ffmpeg on PATH.
def test_verify_ffmpeg_available_finds_the_real_ffmpeg_on_this_host() -> None:
    executable_path = verify_ffmpeg_available()

    assert executable_path.is_file()
    assert executable_path.name == "ffmpeg"


def test_verify_ffmpeg_available_raises_encoding_error_when_ffmpeg_is_missing(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_directory = tmp_path / "empty-bin"
    empty_directory.mkdir()
    monkeypatch.setenv("PATH", str(empty_directory))

    with pytest.raises(EncodingError) as error_info:
        verify_ffmpeg_available()

    assert "ffmpeg executable not found" in str(error_info.value)


@pytest.mark.parametrize(
    ("pre_existing_content", "expected_committed_content"),
    [
        pytest.param(
            None,
            b"\x10" * 24 + b"\x20" * 24,
            id="fresh-destination",
        ),
        pytest.param(
            b"previous video bytes",
            b"\x10" * 24 + b"\x20" * 24,
            id="replaces-a-pre-existing-destination",
        ),
    ],
)
def test_open_ffmpeg_frame_sink_commits_the_temporary_file_only_after_the_block(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    pre_existing_content: bytes | None,
    expected_committed_content: bytes,
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text(
        '#!/bin/sh\nfor last_argument in "$@"; do :; done\n/bin/cat > "$last_argument"\n'
    )
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"
    if pre_existing_content is not None:
        output_path.write_bytes(pre_existing_content)

    with open_ffmpeg_frame_sink(
        output_path,
        EncodingConfig(),
        FrameDimensions(width=4, height=2),
    ) as sink:
        sink.write_rgb24_frame(b"\x10" * 24)
        sink.write_rgb24_frame(b"\x20" * 24)
        entries_inside_block = sorted(path.name for path in output_directory.iterdir())
        temporary_entries = [
            entry_name for entry_name in entries_inside_block if entry_name != output_path.name
        ]
        if pre_existing_content is None:
            assert not output_path.exists()
        else:
            assert output_path.read_bytes() == pre_existing_content
        assert len(temporary_entries) == 1
        assert not temporary_entries[0].endswith(".mp4")

    assert sorted(path.name for path in output_directory.iterdir()) == [output_path.name]
    assert output_path.read_bytes() == expected_committed_content


@pytest.mark.parametrize(
    ("pre_existing_content", "expected_remaining_entries"),
    [
        pytest.param(
            None,
            [],
            id="failed-run-leaves-no-destination",
        ),
        pytest.param(
            b"previous video bytes",
            ["time-lapse.mp4"],
            id="failed-run-keeps-the-pre-existing-destination",
        ),
    ],
)
def test_open_ffmpeg_frame_sink_discards_the_temporary_file_on_a_failed_run(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    pre_existing_content: bytes | None,
    expected_remaining_entries: list[str],
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text(
        "#!/bin/sh\n/bin/cat > /dev/null\nprintf 'unable to encode raw frames\\n' >&2\nexit 3\n"
    )
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"
    if pre_existing_content is not None:
        output_path.write_bytes(pre_existing_content)

    with (
        pytest.raises(EncodingError) as error_info,
        open_ffmpeg_frame_sink(
            output_path,
            EncodingConfig(),
            FrameDimensions(width=4, height=2),
        ) as sink,
    ):
        sink.write_rgb24_frame(b"\x10" * 24)

    message = str(error_info.value)
    assert "ffmpeg encode failed" in message
    assert "3" in message
    assert sorted(path.name for path in output_directory.iterdir()) == expected_remaining_entries
    if pre_existing_content is not None:
        assert output_path.read_bytes() == pre_existing_content


@pytest.mark.parametrize(
    ("pre_existing_content", "expected_remaining_entries"),
    [
        pytest.param(
            None,
            [],
            id="caller-error-leaves-no-destination",
        ),
        pytest.param(
            b"previous video bytes",
            ["time-lapse.mp4"],
            id="caller-error-keeps-the-pre-existing-destination",
        ),
    ],
)
def test_open_ffmpeg_frame_sink_discards_the_encoding_when_the_caller_raises(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    pre_existing_content: bytes | None,
    expected_remaining_entries: list[str],
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text("#!/bin/sh\n/bin/cat > /dev/null\nexit 0\n")
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"
    if pre_existing_content is not None:
        output_path.write_bytes(pre_existing_content)

    with (
        pytest.raises(RuntimeError, match="frame stage failed"),
        open_ffmpeg_frame_sink(
            output_path,
            EncodingConfig(),
            FrameDimensions(width=4, height=2),
        ) as sink,
    ):
        sink.write_rgb24_frame(b"\x10" * 24)
        raise RuntimeError("frame stage failed")

    assert sorted(path.name for path in output_directory.iterdir()) == expected_remaining_entries
    if pre_existing_content is not None:
        assert output_path.read_bytes() == pre_existing_content


def test_open_ffmpeg_frame_sink_drains_a_large_stderr_stream_without_deadlock(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text(
        "#!/bin/sh\n"
        "/bin/cat > /dev/null\n"
        "padding='" + "x" * 256 + "'\n"
        "counter=0\n"
        'while [ "$counter" -lt 4096 ]; do\n'
        "    printf '%s\\n' \"$padding\" >&2\n"
        "    counter=$((counter + 1))\n"
        "done\n"
        'for last_argument in "$@"; do :; done\n'
        "printf 'encoded-bytes' > \"$last_argument\"\n"
        "exit 0\n"
    )
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"
    failures: list[BaseException] = []

    def run_sink() -> None:
        try:
            with open_ffmpeg_frame_sink(
                output_path,
                EncodingConfig(),
                FrameDimensions(width=4, height=2),
            ) as sink:
                sink.write_rgb24_frame(b"\x10" * 24)
        except BaseException as error:
            failures.append(error)

    worker = threading.Thread(target=run_sink)
    worker.start()
    worker.join(timeout=30)

    assert not worker.is_alive()
    assert failures == []
    assert output_path.read_bytes() == b"encoded-bytes"


def test_open_ffmpeg_frame_sink_maps_a_broken_pipe_to_encoding_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text("#!/bin/sh\nexit 0\n")
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"

    with (
        pytest.raises(EncodingError) as error_info,
        open_ffmpeg_frame_sink(
            output_path,
            EncodingConfig(),
            FrameDimensions(width=512, height=512),
        ) as sink,
    ):
        sink.write_rgb24_frame(b"\x00" * (512 * 512 * 3))

    assert "ffmpeg input pipe broke" in str(error_info.value)
    assert sorted(path.name for path in output_directory.iterdir()) == []


def test_open_ffmpeg_frame_sink_bounds_a_long_stderr_line(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text(
        "#!/bin/sh\n"
        "/bin/cat > /dev/null\n"
        "long_line='0123456789'\n"
        'while [ "${#long_line}" -lt 5000 ]; do\n'
        '    long_line="${long_line}${long_line}"\n'
        "done\n"
        "printf '%s\\n' \"$long_line\" >&2\n"
        "printf 'second detail line\\n' >&2\n"
        "exit 1\n"
    )
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"

    with (
        pytest.raises(EncodingError) as error_info,
        open_ffmpeg_frame_sink(
            output_path,
            EncodingConfig(),
            FrameDimensions(width=4, height=2),
        ) as sink,
    ):
        sink.write_rgb24_frame(b"\x10" * 24)

    message = str(error_info.value)
    assert "ffmpeg encode failed" in message
    assert "1" in message
    assert len(message) < 320
    assert "\n" not in message
    assert sorted(path.name for path in output_directory.iterdir()) == []


def test_open_ffmpeg_frame_sink_maps_an_unwritable_parent_directory_to_encoding_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text("#!/bin/sh\n/bin/cat > /dev/null\nexit 0\n")
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"

    output_directory.chmod(0o500)
    try:
        with (
            pytest.raises(EncodingError) as error_info,
            open_ffmpeg_frame_sink(
                output_path,
                EncodingConfig(),
                FrameDimensions(width=4, height=2),
            ),
        ):
            pass
    finally:
        output_directory.chmod(0o700)

    assert "cannot write the output file" in str(error_info.value)
    assert sorted(path.name for path in output_directory.iterdir()) == []


def test_open_ffmpeg_frame_sink_maps_a_vanished_output_directory_to_encoding_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text("#!/bin/sh\n/bin/cat > /dev/null\nexit 0\n")
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"

    with (
        pytest.raises(EncodingError) as error_info,
        open_ffmpeg_frame_sink(
            output_path,
            EncodingConfig(),
            FrameDimensions(width=4, height=2),
        ) as sink,
    ):
        sink.write_rgb24_frame(b"\x10" * 24)
        for temporary_entry in output_directory.iterdir():
            temporary_entry.unlink()
        output_directory.rmdir()

    assert "cannot write the output file" in str(error_info.value)
    assert not output_directory.exists()


def test_open_ffmpeg_frame_sink_discards_the_temporary_file_when_the_commit_fails(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text("#!/bin/sh\n/bin/cat > /dev/null\nexit 0\n")
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"
    output_path.write_bytes(b"previous video bytes")

    def fail_replace(source: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
        raise OSError("cross-device link")

    monkeypatch.setattr(os, "replace", fail_replace)

    with (
        pytest.raises(EncodingError) as error_info,
        open_ffmpeg_frame_sink(
            output_path,
            EncodingConfig(),
            FrameDimensions(width=4, height=2),
        ) as sink,
    ):
        sink.write_rgb24_frame(b"\x10" * 24)

    assert "cannot write the output file" in str(error_info.value)
    assert sorted(path.name for path in output_directory.iterdir()) == ["time-lapse.mp4"]
    assert output_path.read_bytes() == b"previous video bytes"


def test_open_ffmpeg_frame_sink_discards_the_encoding_on_keyboard_interrupt(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_directory = tmp_path / "stub"
    stub_directory.mkdir()
    stub_path = stub_directory / "ffmpeg"
    stub_path.write_text("#!/bin/sh\n/bin/cat > /dev/null\nexit 0\n")
    stub_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(stub_directory))
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    output_path = output_directory / "time-lapse.mp4"
    output_path.write_bytes(b"previous video bytes")

    with (
        pytest.raises(KeyboardInterrupt),
        open_ffmpeg_frame_sink(
            output_path,
            EncodingConfig(),
            FrameDimensions(width=4, height=2),
        ) as sink,
    ):
        sink.write_rgb24_frame(b"\x10" * 24)
        raise KeyboardInterrupt

    assert sorted(path.name for path in output_directory.iterdir()) == ["time-lapse.mp4"]
    assert output_path.read_bytes() == b"previous video bytes"
