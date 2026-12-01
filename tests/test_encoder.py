"""Verify the ffmpeg command builder and the atomic streaming frame sink."""

import collections.abc
import os
import pathlib
import shutil
import subprocess
import sys
import threading
import time

import pytest

from i2v import _encoder
from i2v._encoder import (
    build_ffmpeg_command,
    open_ffmpeg_frame_sink,
    verify_ffmpeg_available,
)
from i2v._errors import EncodingError
from i2v._models import EncodingConfig, FrameDimensions, VideoCodec

# A stub encoder announces its readiness through a marker file; this bound keeps a
# stub that never starts from hanging the suite instead of failing loudly.
ENCODER_STUB_STARTUP_TIMEOUT_SECONDS = 10.0
# The shutdown cases must fail rather than hang when cleanup stops terminating, so a
# watchdog releases the stub child after this long and the elapsed assertion fails.
ENCODER_STOP_WATCHDOG_SECONDS = 5.0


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


@pytest.fixture
def install_ffmpeg_stub(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> collections.abc.Callable[[str], pathlib.Path]:
    """Install a shell script named ffmpeg as the only executable on PATH."""
    stub_directory = tmp_path / "stub-bin"
    stub_directory.mkdir()

    def install(script_text: str) -> pathlib.Path:
        stub_path = stub_directory / "ffmpeg"
        stub_path.write_text(script_text)
        stub_path.chmod(0o755)
        monkeypatch.setenv("PATH", str(stub_directory))
        return stub_path

    return install


@pytest.mark.parametrize(
    ("codec", "encoder_stub_script"),
    [
        pytest.param(
            VideoCodec.H264,
            "#!/bin/sh\n"
            "/bin/cat <<'ENCODER_TABLE'\n"
            "Encoders:\n"
            " V..... = Video\n"
            " ------\n"
            " V....D libx264              libx264 H.264 / AVC (codec h264)\n"
            " V....D libx264rgb           libx264 H.264 / AVC RGB (codec h264)\n"
            "ENCODER_TABLE\n",
            id="h264-build-lists-libx264",
        ),
        pytest.param(
            VideoCodec.H265,
            "#!/bin/sh\n"
            "/bin/cat <<'ENCODER_TABLE'\n"
            "Encoders:\n"
            " V..... = Video\n"
            " ------\n"
            " V....D libx265              libx265 H.265 / HEVC (codec hevc)\n"
            "ENCODER_TABLE\n",
            id="h265-build-lists-libx265",
        ),
    ],
)
def test_verify_ffmpeg_available_accepts_a_build_that_lists_the_requested_encoder(
    install_ffmpeg_stub: collections.abc.Callable[[str], pathlib.Path],
    codec: VideoCodec,
    encoder_stub_script: str,
) -> None:
    stub_path = install_ffmpeg_stub(encoder_stub_script)

    assert verify_ffmpeg_available(codec) == stub_path


@pytest.mark.parametrize(
    ("codec", "encoder_stub_script", "expected_missing_encoder_name"),
    [
        pytest.param(
            VideoCodec.H265,
            "#!/bin/sh\n"
            "/bin/cat <<'ENCODER_TABLE'\n"
            "Encoders:\n"
            " V..... = Video\n"
            " ------\n"
            " V....D libx264              libx264 H.264 / AVC (codec h264)\n"
            " V....D mpeg4                MPEG-4 part 2\n"
            "ENCODER_TABLE\n",
            "libx265",
            id="h265-requested-on-a-build-without-hevc",
        ),
        pytest.param(
            VideoCodec.H264,
            "#!/bin/sh\n"
            "/bin/cat <<'ENCODER_TABLE'\n"
            "Encoders:\n"
            " ------\n"
            " V....D libx265              libx265 H.265 / HEVC (codec hevc)\n"
            "ENCODER_TABLE\n",
            "libx264",
            id="h264-requested-on-a-build-without-avc",
        ),
        pytest.param(
            VideoCodec.H264,
            "#!/bin/sh\n"
            "/bin/cat <<'ENCODER_TABLE'\n"
            "Encoders:\n"
            " ------\n"
            " V....D libx264rgb           libx264 H.264 / AVC RGB (codec h264)\n"
            " V....D mpeg4                MPEG-4 part 2\n"
            "ENCODER_TABLE\n",
            "libx264",
            id="description-column-mention-is-not-an-encoder-row",
        ),
        pytest.param(
            VideoCodec.H264,
            "#!/bin/sh\n"
            "/bin/cat <<'ENCODER_TABLE'\n"
            "Encoders:\n"
            " V....D libx264              libx264 H.264 / AVC (codec h264)\n"
            " ------\n"
            " V....D mpeg4                MPEG-4 part 2\n"
            "ENCODER_TABLE\n",
            "libx264",
            id="encoder-row-above-the-table-separator-does-not-count",
        ),
    ],
)
def test_verify_ffmpeg_available_rejects_a_build_without_the_requested_encoder(
    install_ffmpeg_stub: collections.abc.Callable[[str], pathlib.Path],
    codec: VideoCodec,
    encoder_stub_script: str,
    expected_missing_encoder_name: str,
) -> None:
    stub_path = install_ffmpeg_stub(encoder_stub_script)

    with pytest.raises(EncodingError) as error_info:
        verify_ffmpeg_available(codec)

    message = str(error_info.value)
    assert expected_missing_encoder_name in message
    assert str(stub_path) not in message


@pytest.mark.parametrize(
    ("codec", "probe_stub_script", "expected_encoder_name"),
    [
        pytest.param(
            VideoCodec.H264,
            "#!/bin/sh\nexit 1\n",
            "libx264",
            id="h264-probe-exits-non-zero",
        ),
        pytest.param(
            VideoCodec.H265,
            "#!/bin/sh\nprintf 'unknown option\\n' >&2\nexit 2\n",
            "libx265",
            id="h265-probe-exits-non-zero",
        ),
    ],
)
def test_verify_ffmpeg_available_rejects_a_failed_encoder_probe(
    install_ffmpeg_stub: collections.abc.Callable[[str], pathlib.Path],
    codec: VideoCodec,
    probe_stub_script: str,
    expected_encoder_name: str,
) -> None:
    install_ffmpeg_stub(probe_stub_script)

    with pytest.raises(EncodingError) as error_info:
        verify_ffmpeg_available(codec)

    message = str(error_info.value)
    assert expected_encoder_name in message
    assert "probe failed" in message


def test_verify_ffmpeg_available_rejects_a_probe_that_times_out(
    install_ffmpeg_stub: collections.abc.Callable[[str], pathlib.Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_ffmpeg_stub("#!/bin/sh\n/bin/sleep 30\n")
    # The real bound would stall the suite for seconds; the probe honours whatever
    # bound the module declares, so a short one proves the timeout branch.
    monkeypatch.setattr(_encoder, "ENCODER_PROBE_TIMEOUT_SECONDS", 0.2)

    with pytest.raises(EncodingError) as error_info:
        verify_ffmpeg_available(VideoCodec.H265)

    message = str(error_info.value)
    assert "libx265" in message
    assert "timed out" in message


def test_verify_ffmpeg_available_maps_a_non_utf8_encoder_table_to_an_encoding_error(
    install_ffmpeg_stub: collections.abc.Callable[[str], pathlib.Path],
) -> None:
    # A broken or hostile ffmpeg can print an arbitrary byte in its table; that byte
    # must degrade to the fixed probe diagnostic instead of a raw decode traceback.
    install_ffmpeg_stub(
        "#!/bin/sh\n"
        "printf 'Encoders:\\n ------\\n"
        " V....D libx264              libx264 H.264 / AVC \\377\\n'\n"
    )

    with pytest.raises(EncodingError) as error_info:
        verify_ffmpeg_available(VideoCodec.H265)

    message = str(error_info.value)
    assert "libx265" in message
    assert "not built into this ffmpeg" in message


def test_verify_ffmpeg_available_maps_a_probe_os_error_to_an_encoding_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_probe(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        raise OSError("permission denied")

    monkeypatch.setattr(shutil, "which", lambda executable_name: "/opt/homebrew/bin/ffmpeg")
    monkeypatch.setattr(subprocess, "run", fail_probe)

    with pytest.raises(EncodingError) as error_info:
        verify_ffmpeg_available(VideoCodec.H264)

    message = str(error_info.value)
    assert "libx264" in message
    assert "cannot be probed" in message


def test_verify_ffmpeg_available_probes_the_located_executable_with_the_encoder_listing(
    install_ffmpeg_stub: collections.abc.Callable[[str], pathlib.Path],
    tmp_path: pathlib.Path,
) -> None:
    recorded_arguments_path = tmp_path / "probe-arguments.txt"
    stub_path = install_ffmpeg_stub(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$@" > "{recorded_arguments_path}"\n'
        "/bin/cat <<'ENCODER_TABLE'\n"
        " ------\n"
        " V....D libx264              libx264 H.264 / AVC (codec h264)\n"
        "ENCODER_TABLE\n"
    )

    executable_path = verify_ffmpeg_available(VideoCodec.H264)

    assert executable_path == stub_path
    assert recorded_arguments_path.read_text().split() == [
        "-nostdin",
        "-hide_banner",
        "-encoders",
    ]


def test_verify_ffmpeg_available_skips_the_encoder_probe_without_a_codec(
    install_ffmpeg_stub: collections.abc.Callable[[str], pathlib.Path],
) -> None:
    stub_path = install_ffmpeg_stub("#!/bin/sh\nexit 1\n")

    assert verify_ffmpeg_available() == stub_path


def test_verify_ffmpeg_available_runs_the_probe_non_interactively_captured_as_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_options: list[dict[str, object]] = []
    encoder_table = (
        "Encoders:\n"
        " V..... = Video\n"
        " ------\n"
        " V....D libx264              libx264 H.264 / AVC (codec h264)\n"
    )

    # The wrapper records the keyword arguments of the real probe call, so the
    # subprocess contract is asserted without spawning an ffmpeg stand-in.
    def record_probe(
        command: list[str],
        stdin: int | None = None,
        capture_output: bool = False,
        text: bool = False,
        timeout: float | None = None,
        check: bool = False,
        errors: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        recorded_options.append(
            {
                "stdin": stdin,
                "capture_output": capture_output,
                "text": text,
                "timeout": timeout,
                "check": check,
                "errors": errors,
            }
        )
        encoder_listing = subprocess.CompletedProcess(command, 0, encoder_table, "")
        return encoder_listing

    monkeypatch.setattr(shutil, "which", lambda executable_name: "/opt/homebrew/bin/ffmpeg")
    monkeypatch.setattr(subprocess, "run", record_probe)

    verify_ffmpeg_available(VideoCodec.H264)

    probe_options = recorded_options[0]
    assert probe_options["stdin"] == subprocess.DEVNULL
    assert probe_options["capture_output"] is True
    assert probe_options["text"] is True
    assert probe_options["check"] is False
    assert probe_options["errors"] == "replace"


@pytest.mark.parametrize(
    ("declared_timeout_seconds", "expected_timeout_seconds"),
    [
        pytest.param(_encoder.ENCODER_PROBE_TIMEOUT_SECONDS, 10.0, id="encoder-probe-timeout"),
        pytest.param(
            _encoder.ENCODER_TERMINATE_TIMEOUT_SECONDS,
            5.0,
            id="encoder-terminate-timeout",
        ),
    ],
)
def test_shipped_encoder_timeouts_keep_their_documented_bounds(
    declared_timeout_seconds: float,
    expected_timeout_seconds: float,
) -> None:
    assert declared_timeout_seconds == expected_timeout_seconds


@pytest.mark.parametrize(
    "codec",
    [
        pytest.param(VideoCodec.H264, id="h264"),
        pytest.param(VideoCodec.H265, id="h265"),
    ],
)
def test_verify_ffmpeg_available_finds_the_real_encoders_on_this_host(codec: VideoCodec) -> None:
    executable_path = verify_ffmpeg_available(codec)

    assert executable_path.name == "ffmpeg"


def test_stop_process_reaps_an_encoder_that_already_exited() -> None:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()

    _encoder._stop_process(process)

    assert process.returncode == 0


def test_stop_process_terminates_a_cooperative_encoder_without_a_hard_kill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    recorded_calls: list[str] = []
    original_wait = process.wait
    original_terminate = process.terminate
    original_kill = process.kill

    def record_terminate() -> None:
        recorded_calls.append("terminate")
        original_terminate()

    def record_kill() -> None:
        recorded_calls.append("kill")
        original_kill()

    # A generous bound keeps a slow interpreter start or a loaded host from turning
    # this cooperative case into the escalation branch.
    monkeypatch.setattr(
        _encoder,
        "ENCODER_TERMINATE_TIMEOUT_SECONDS",
        ENCODER_STUB_STARTUP_TIMEOUT_SECONDS,
    )
    monkeypatch.setattr(process, "terminate", record_terminate)
    monkeypatch.setattr(process, "kill", record_kill)
    try:
        _encoder._stop_process(process)

        assert recorded_calls == ["terminate"]
        assert process.returncode is not None
    finally:
        if process.poll() is None:
            original_kill()
        original_wait()


def _wait_until_file_exists(target_path: pathlib.Path) -> bool:
    """Wait briefly for a stub's readiness marker so the stub reached a known state."""
    deadline = time.monotonic() + ENCODER_STUB_STARTUP_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if target_path.exists():
            return True
        time.sleep(0.01)
    return target_path.exists()


def test_stop_process_escalates_to_a_hard_kill_when_terminate_is_ignored(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readiness_path = tmp_path / "encoder-ready.txt"
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import pathlib, signal, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "pathlib.Path(sys.argv[1]).write_text('ready')\n"
            "time.sleep(30)\n",
            str(readiness_path),
        ]
    )
    recorded_calls: list[str] = []
    recorded_wait_timeouts: list[float | None] = []
    original_wait = process.wait
    original_terminate = process.terminate
    original_kill = process.kill

    def record_wait(timeout: float | None = None) -> int:
        recorded_calls.append("wait")
        recorded_wait_timeouts.append(timeout)
        return original_wait(timeout=timeout)

    def record_terminate() -> None:
        recorded_calls.append("terminate")
        original_terminate()

    def record_kill() -> None:
        recorded_calls.append("kill")
        original_kill()

    # The real bound would stall the suite for seconds; a short one still proves
    # that the shutdown waits for the declared bound before escalating.
    monkeypatch.setattr(_encoder, "ENCODER_TERMINATE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(process, "wait", record_wait)
    monkeypatch.setattr(process, "terminate", record_terminate)
    monkeypatch.setattr(process, "kill", record_kill)
    # The marker proves the stub already ignores SIGTERM, so the escalate branch is
    # not skipped by a default disposition racing the startup.
    assert _wait_until_file_exists(readiness_path)

    try:
        started_at = time.monotonic()
        _encoder._stop_process(process)
        elapsed_seconds = time.monotonic() - started_at

        assert recorded_calls == ["terminate", "wait", "kill", "wait"]
        assert recorded_wait_timeouts == [0.2, 0.2]
        assert elapsed_seconds < ENCODER_STOP_WATCHDOG_SECONDS
        assert process.returncode is not None
    finally:
        if process.poll() is None:
            original_kill()
        original_wait()


def test_stop_process_bounds_the_final_reap_when_the_hard_kill_fails(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readiness_path = tmp_path / "encoder-ready.txt"
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import pathlib, signal, sys, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "pathlib.Path(sys.argv[1]).write_text('ready')\n"
            "time.sleep(30)\n",
            str(readiness_path),
        ]
    )
    recorded_wait_timeouts: list[float | None] = []
    original_wait = process.wait
    original_kill = process.kill

    def record_wait(timeout: float | None = None) -> int:
        recorded_wait_timeouts.append(timeout)
        return original_wait(timeout=timeout)

    def fail_kill() -> None:
        raise OSError("the encoder process group is already gone")

    # The watchdog kills the stub for real if the reap ever stops being bounded, so
    # a regression fails this case instead of hanging the whole suite.
    watchdog = threading.Timer(ENCODER_STOP_WATCHDOG_SECONDS, original_kill)
    monkeypatch.setattr(_encoder, "ENCODER_TERMINATE_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(process, "wait", record_wait)
    monkeypatch.setattr(process, "kill", fail_kill)
    assert _wait_until_file_exists(readiness_path)

    try:
        watchdog.start()
        started_at = time.monotonic()
        _encoder._stop_process(process)
        elapsed_seconds = time.monotonic() - started_at
    finally:
        watchdog.cancel()
        if process.poll() is None:
            original_kill()
        original_wait()

    assert elapsed_seconds < ENCODER_STOP_WATCHDOG_SECONDS / 2
    assert recorded_wait_timeouts == [0.2, 0.2]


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
