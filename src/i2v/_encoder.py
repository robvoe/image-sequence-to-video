"""Build the ffmpeg argument vector and stream raw frames into its stdin pipe."""

import collections.abc
import contextlib
import dataclasses
import os
import pathlib
import shutil
import subprocess
import tempfile
import typing

from ._errors import EncodingError
from ._models import EncodingConfig, FrameDimensions, FrameSinkProtocol, VideoCodec

# ffmpeg is resolved through PATH like every other CLI tool the user runs, so a
# Homebrew, system, or self-built install all work without extra configuration.
FFMPEG_EXECUTABLE_NAME = "ffmpeg"

# The frame stages hand over the exact byte layout PIL produces, and rgb24 is the
# only rawvideo pixel format that describes it without chroma subsampling.
FRAME_PIXEL_FORMAT = "rgb24"
# yuv420p is the 8-bit 4:2:0 profile every player decodes; ffmpeg would pick it
# for libx264 anyway, but the spec pins it explicitly for both codecs.
OUTPUT_PIXEL_FORMAT = "yuv420p"

# The codec names are ffmpeg's encoder identifiers, not codec-family shortcuts,
# so the muxer never silently falls back to a different implementation.
H264_ENCODER_NAME = "libx264"
H265_ENCODER_NAME = "libx265"
# QuickTime and Safari only play HEVC inside MP4 when the sample entry carries the
# hvc1 compatibility tag, so the tag is set on the stream itself.
HEVC_COMPATIBILITY_TAG = "hvc1"

# The moov atom must lead the file so players can start while the download runs.
MOVFLAGS_VALUE = "+faststart"

# The encoder pre-flight only reads a local encoder table, so a wedged ffmpeg
# install must never delay the run past this bound instead of failing cleanly.
ENCODER_PROBE_TIMEOUT_SECONDS = 10.0
# ffmpeg closes its banner with this dashed line and lists the encoder table
# below it, so only rows under the marker can name an available encoder.
ENCODER_TABLE_SEPARATOR = "------"
# A hostile or broken ffmpeg can print any byte in its encoder table; replacing the
# undecodable ones keeps that failure inside the fixed probe diagnostic instead of
# escaping as a raw UnicodeDecodeError.
ENCODER_TABLE_TEXT_ERROR_POLICY = "replace"
# A terminated encoder normally exits at once; this bound keeps a wedged process
# from hanging the cleanup path before the escalation to a hard kill.
ENCODER_TERMINATE_TIMEOUT_SECONDS = 5.0

# A diagnostic is allowlisted data only: the category, the exit status, and one
# short stderr line. Reading at most this many bytes and truncating the collapsed
# text keeps a failing encoder from turning an error message into a buffer dump.
STDERR_SUMMARY_READ_LIMIT_BYTES = 8192
STDERR_SUMMARY_MAX_CHARACTERS = 200

# Fixed diagnostic categories let users and logs match on a stable phrase without
# leaking the environment, the frame payload, or the encoder's whole output.
MISSING_EXECUTABLE_DIAGNOSTIC = "ffmpeg executable not found"
MISSING_ENCODER_DIAGNOSTIC = "ffmpeg encoder not found"
ENCODER_PROBE_FAILED_DIAGNOSTIC = "ffmpeg encoder probe failed"
BROKEN_PIPE_DIAGNOSTIC = "ffmpeg input pipe broke"
ENCODING_FAILED_DIAGNOSTIC = "ffmpeg encode failed"
# A permissions, space, or vanished-directory failure on the destination must read
# as an expected error too, never as a raw OSError traceback.
OUTPUT_WRITE_DIAGNOSTIC = "cannot write the output file"

# A dot-prefixed sibling name keeps the partial file hidden in directory listings,
# and its .partial suffix deliberately carries no .mp4 so the sibling name can
# never steer the muxer's format choice.
TEMPORARY_FILE_PREFIX = ".i2v-encode-"
TEMPORARY_FILE_SUFFIX = ".partial"


@dataclasses.dataclass(frozen=True, slots=True)
class _EncoderRun:
    """Hold a running encoder process and the stdin pipe feeding it raw frames."""

    process: subprocess.Popen[bytes]
    standard_input: typing.IO[bytes]


class _PipedFrameSink:
    """Deliver raw rgb24 frames to a running encoder's standard input."""

    def __init__(self, standard_input: typing.IO[bytes]) -> None:
        """Store the encoder pipe every frame is written to."""
        self._standard_input = standard_input

    def write_rgb24_frame(self, frame_bytes: bytes) -> None:
        """Write one raw rgb24 Video Frame to the encoder pipe unchanged."""
        try:
            self._standard_input.write(frame_bytes)
            self._standard_input.flush()
        except OSError as error:
            # BrokenPipeError is an OSError; a dead encoder must surface as our own
            # fixed diagnostic instead of a raw pipe traceback.
            raise EncodingError(
                f"{BROKEN_PIPE_DIAGNOSTIC}: the encoder stopped reading raw frames"
            ) from error


def verify_ffmpeg_available(codec: VideoCodec | None = None) -> pathlib.Path:
    """Locate the ffmpeg executable on PATH and optionally require a codec encoder.

    Args:
        codec: The Video Codec whose encoder ffmpeg must provide; `None` only
            locates the executable.

    Returns:
        The path of the ffmpeg executable found on PATH.

    Raises:
        EncodingError: If no ffmpeg executable is available on PATH, or its
            encoder table does not list the encoder of the given codec.
    """
    executable_path = shutil.which(FFMPEG_EXECUTABLE_NAME)
    if executable_path is None:
        raise EncodingError(
            f"{MISSING_EXECUTABLE_DIAGNOSTIC}: install ffmpeg and make it available on PATH"
        )
    resolved_path = pathlib.Path(executable_path)
    if codec is not None:
        _require_encoder_available(resolved_path, codec)
    return resolved_path


def _require_encoder_available(ffmpeg_executable: pathlib.Path, codec: VideoCodec) -> None:
    """Raise unless the encoder table of the given ffmpeg lists the codec's encoder."""
    encoder_name = _encoder_name(codec)
    encoder_names = _read_encoder_names(ffmpeg_executable, encoder_name)
    if encoder_name in encoder_names:
        return
    raise EncodingError(
        f"{MISSING_ENCODER_DIAGNOSTIC}: {encoder_name} is not built into this ffmpeg"
    )


def _encoder_name(codec: VideoCodec) -> str:
    """Return the ffmpeg encoder identifier that writes the given codec."""
    if codec is VideoCodec.H265:
        return H265_ENCODER_NAME
    return H264_ENCODER_NAME


def _read_encoder_names(ffmpeg_executable: pathlib.Path, encoder_name: str) -> set[str]:
    """Run the encoder listing probe and return every encoder name it lists."""
    try:
        probe = subprocess.run(
            [str(ffmpeg_executable), "-nostdin", "-hide_banner", "-encoders"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors=ENCODER_TABLE_TEXT_ERROR_POLICY,
            timeout=ENCODER_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise EncodingError(
            f"{ENCODER_PROBE_FAILED_DIAGNOSTIC}: {encoder_name} probe timed out"
        ) from error
    except OSError as error:
        raise EncodingError(
            f"{ENCODER_PROBE_FAILED_DIAGNOSTIC}: {encoder_name} cannot be probed"
        ) from error
    if probe.returncode != 0:
        raise EncodingError(
            f"{ENCODER_PROBE_FAILED_DIAGNOSTIC}: {encoder_name} probe exited "
            f"with status {probe.returncode}"
        )
    return _parse_encoder_names(probe.stdout)


def _parse_encoder_names(encoder_table_text: str) -> set[str]:
    """Collect the encoder-name column of every row below the table separator."""
    encoder_names: set[str] = set()
    is_inside_table = False
    for line in encoder_table_text.splitlines():
        if line.strip() == ENCODER_TABLE_SEPARATOR:
            is_inside_table = True
            continue
        if not is_inside_table:
            continue
        tokens = line.split()
        # The flag column precedes the name and the free-text description follows
        # it, so only the second column identifies the encoder itself.
        if len(tokens) < 2:
            continue
        encoder_names.add(tokens[1])
    return encoder_names


def build_ffmpeg_command(
    ffmpeg_executable: pathlib.Path,
    encoding_config: EncodingConfig,
    target_dimensions: FrameDimensions,
    destination_path: pathlib.Path,
) -> list[str]:
    """Build the ffmpeg argument vector that muxes raw rgb24 frames from stdin.

    Args:
        ffmpeg_executable: The ffmpeg executable to start.
        encoding_config: Playback frame rate, codec, and Constant Rate Factor.
        target_dimensions: The frame size every raw frame is written at.
        destination_path: The file ffmpeg muxes into, which may be a temporary
            sibling of the final destination.

    Returns:
        The argument vector, ready to be started without a shell.
    """
    frame_rate_text = _format_frame_rate(encoding_config.fps)
    codec_arguments = _codec_arguments(encoding_config)
    return [
        str(ffmpeg_executable),
        # A closed or redirected stdin must never make ffmpeg wait for keystrokes.
        "-nostdin",
        "-hide_banner",
        # Only real errors reach the drained stderr, keeping the diagnostic tiny.
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        FRAME_PIXEL_FORMAT,
        "-video_size",
        f"{target_dimensions.width}x{target_dimensions.height}",
        "-framerate",
        frame_rate_text,
        "-i",
        "pipe:0",
        "-an",
        *codec_arguments,
        "-movflags",
        MOVFLAGS_VALUE,
        # The format precedes the destination so a sibling temporary name without
        # an .mp4 suffix cannot confuse the muxer.
        "-f",
        "mp4",
        str(destination_path),
    ]


def _format_frame_rate(frame_rate: float) -> str:
    """Render a frame rate without a pointless trailing decimal suffix."""
    # repr gives the shortest round-trip form, so 29.97 stays exact and only an
    # integral rate loses its ".0".
    return repr(frame_rate).removesuffix(".0")


def _codec_arguments(encoding_config: EncodingConfig) -> tuple[str, ...]:
    """Return the encoder, quality, and compatibility arguments of the codec."""
    crf_text = str(encoding_config.crf)
    encoder_name = _encoder_name(encoding_config.codec)
    if encoding_config.codec is VideoCodec.H265:
        return (
            "-c:v",
            encoder_name,
            "-crf",
            crf_text,
            "-tag:v",
            HEVC_COMPATIBILITY_TAG,
            "-pix_fmt",
            OUTPUT_PIXEL_FORMAT,
        )
    return ("-c:v", encoder_name, "-crf", crf_text, "-pix_fmt", OUTPUT_PIXEL_FORMAT)


def open_ffmpeg_frame_sink(
    output_path: pathlib.Path,
    encoding_config: EncodingConfig,
    target_dimensions: FrameDimensions,
) -> contextlib.AbstractContextManager[FrameSinkProtocol]:
    """Open a sink that streams raw rgb24 frames into a new ffmpeg process.

    The encoder muxes into a sibling temporary file which replaces `output_path`
    atomically only after a clean exit; any failure leaves an already existing
    `output_path` untouched. Overwrite policy belongs to the caller: the sink
    always passes `-y`, so refusing an existing `output_path` is the CLI parser's
    `--overwrite` decision. The caller must also write at least one frame,
    because a zero-frame run still commits a stream-less container on exit `0`.

    Args:
        output_path: The final `.mp4` destination.
        encoding_config: Playback frame rate, codec, and Constant Rate Factor.
        target_dimensions: The frame size every written frame must have.

    Returns:
        A context manager yielding the frame sink.

    Raises:
        EncodingError: If ffmpeg is unavailable, the destination cannot be
            written, the pipe breaks, or the encoder exits with a non-zero
            status.
    """
    # --overwrite is the caller's duty: the sink always passes -y and always
    # commits with os.replace, so refusing an existing destination belongs to the
    # CLI parser, not here.
    return _stream_frames_into_ffmpeg(output_path, encoding_config, target_dimensions)


@contextlib.contextmanager
def _stream_frames_into_ffmpeg(
    output_path: pathlib.Path,
    encoding_config: EncodingConfig,
    target_dimensions: FrameDimensions,
) -> collections.abc.Iterator[FrameSinkProtocol]:
    """Run one encoder process and publish its temporary file after a clean exit."""
    ffmpeg_executable = verify_ffmpeg_available()
    temporary_path = _create_sibling_temporary_path(output_path)
    command = build_ffmpeg_command(
        ffmpeg_executable,
        encoding_config,
        target_dimensions,
        temporary_path,
    )
    try:
        # stderr goes to an unnamed temporary file instead of a pipe: a regular file
        # never fills an OS pipe buffer, so a long libx265 run cannot deadlock while
        # nobody reads.
        with _open_stderr_capture() as stderr_capture:
            run = _spawn_encoder(command, stderr_capture)
            try:
                yield _PipedFrameSink(run.standard_input)
                _commit_encoder_run(run, temporary_path, output_path, stderr_capture)
            except BaseException:
                _stop_encoder(run)
                raise
    except BaseException:
        _remove_temporary_file(temporary_path)
        raise


def _spawn_encoder(command: list[str], stderr_capture: typing.IO[bytes]) -> _EncoderRun:
    """Start the encoder with a writable stdin pipe and a file-backed stderr."""
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=stderr_capture,
    )
    standard_input = process.stdin
    if standard_input is None:
        _stop_process(process)
        raise EncodingError(f"{BROKEN_PIPE_DIAGNOSTIC}: the encoder stdin pipe is unavailable")
    return _EncoderRun(process=process, standard_input=standard_input)


def _open_stderr_capture() -> typing.IO[bytes]:
    """Open the disk-backed stderr sink that keeps a long encode from deadlocking."""
    try:
        return tempfile.TemporaryFile()
    except OSError as error:
        raise EncodingError(
            f"{OUTPUT_WRITE_DIAGNOSTIC}: the encoder stderr capture is unavailable"
        ) from error


def _create_sibling_temporary_path(output_path: pathlib.Path) -> pathlib.Path:
    """Reserve a unique temporary file beside the destination for the atomic rename."""
    try:
        file_descriptor, temporary_path_text = tempfile.mkstemp(
            prefix=f"{TEMPORARY_FILE_PREFIX}{output_path.stem}-",
            suffix=TEMPORARY_FILE_SUFFIX,
            dir=output_path.parent,
        )
    except OSError as error:
        raise EncodingError(
            f"{OUTPUT_WRITE_DIAGNOSTIC}: {output_path} cannot be written"
        ) from error
    # ffmpeg opens the reserved path itself; the reservation handle only keeps the
    # name unique.
    os.close(file_descriptor)
    return pathlib.Path(temporary_path_text)


def _commit_encoder_run(
    run: _EncoderRun,
    temporary_path: pathlib.Path,
    output_path: pathlib.Path,
    stderr_capture: typing.IO[bytes],
) -> None:
    """Close the frame pipe, require a clean encoder exit, then move the file into place."""
    try:
        run.standard_input.close()
    except OSError as error:
        raise EncodingError(
            f"{BROKEN_PIPE_DIAGNOSTIC}: the encoder stopped reading raw frames"
        ) from error
    return_code = run.process.wait()
    if return_code != 0:
        raise EncodingError(_describe_failed_run(return_code, stderr_capture))
    _publish_output_file(temporary_path, output_path)


def _publish_output_file(temporary_path: pathlib.Path, output_path: pathlib.Path) -> None:
    """Move the finished temporary file onto the destination in one atomic rename."""
    try:
        os.replace(temporary_path, output_path)
    except OSError as error:
        raise EncodingError(
            f"{OUTPUT_WRITE_DIAGNOSTIC}: {output_path} cannot be replaced"
        ) from error


def _stop_encoder(run: _EncoderRun) -> None:
    """Close the frame pipe and stop the encoder if it still runs."""
    with contextlib.suppress(OSError):
        run.standard_input.close()
    _stop_process(run.process)


def _stop_process(process: subprocess.Popen[bytes]) -> None:
    """Terminate the encoder if it still runs, then reap it within the terminate bound."""
    if process.poll() is None:
        _terminate_then_kill(process)
    # A hard kill that itself fails must not turn cleanup into an unbounded wait, so
    # the final reap honours the same bound as the terminate wait.
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.wait(timeout=ENCODER_TERMINATE_TIMEOUT_SECONDS)


def _terminate_then_kill(process: subprocess.Popen[bytes]) -> None:
    """Ask the encoder to exit and kill it once the terminate wait expires."""
    with contextlib.suppress(OSError):
        process.terminate()
    try:
        process.wait(timeout=ENCODER_TERMINATE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        # An encoder wedged in a blocking syscall ignores SIGTERM, so the hard kill
        # is the only way to keep the cleanup path from blocking.
        with contextlib.suppress(OSError):
            process.kill()


def _remove_temporary_file(temporary_path: pathlib.Path) -> None:
    """Delete a temporary encoder output file if it still exists."""
    with contextlib.suppress(OSError):
        temporary_path.unlink()


def _describe_failed_run(return_code: int, stderr_capture: typing.IO[bytes]) -> str:
    """Build a bounded diagnostic from the exit status and the drained stderr."""
    summary = _summarize_stderr(stderr_capture)
    if not summary:
        return f"{ENCODING_FAILED_DIAGNOSTIC} with exit status {return_code}"
    return f"{ENCODING_FAILED_DIAGNOSTIC} with exit status {return_code}: {summary}"


def _summarize_stderr(stderr_capture: typing.IO[bytes]) -> str:
    """Return one bounded line of whitespace-collapsed encoder stderr text."""
    stderr_capture.seek(0)
    raw_bytes = stderr_capture.read(STDERR_SUMMARY_READ_LIMIT_BYTES)
    collapsed_text = " ".join(raw_bytes.decode("utf-8", errors="replace").split())
    return collapsed_text[:STDERR_SUMMARY_MAX_CHARACTERS]
