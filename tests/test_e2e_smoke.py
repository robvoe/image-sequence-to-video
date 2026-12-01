"""End-to-end smoke tests that drive the real CLI, ffmpeg, and ffprobe on synthetic media."""

import dataclasses
import fcntl
import json
import os
import pathlib
import pty
import select
import shutil
import struct
import subprocess
import sys
import termios
import typing

import PIL.ExifTags
import PIL.Image
import pytest

from i2v.cli import main

# One image fixture carries everything needed to materialize it: relative path,
# stored pixel size, RGB fill, container format, IFD0 tags, and Exif-sub-IFD tags.
ImageFileFixture = tuple[
    str,
    tuple[int, int],
    tuple[int, int, int],
    str,
    dict[int, int],
    dict[int, int | float | str],
]

# Every claim here is read back from the written media, never from the render
# pipeline's own reports.
FFPROBE_ARGUMENTS = (
    "ffprobe",
    "-v",
    "error",
    "-print_format",
    "json",
    "-show_streams",
    "-show_format",
)
# Raw rgb24 payloads have no padding, so one frame is exactly this many bytes.
RGB_CHANNEL_COUNT = 3
# An MP4 box header is a 4-byte big-endian size plus a 4-byte type.
BOX_HEADER_BYTES = 8
# A size field of 1 announces a 64-bit `largesize` after the type.
LARGESIZE_BOX_SIZE = 1
LARGESIZE_HEADER_BYTES = 16
# `moov` must precede `mdat` for progressive playback of a `+faststart` file.
BOX_TYPE_MOOV = "moov"
BOX_TYPE_MDAT = "mdat"
# A compact 16:9 canvas keeps every encode short while staying even on both edges.
SMALL_CANVAS_WIDTH = 320
SMALL_CANVAS_HEIGHT = 180
# Encoder ringing leaks a few levels into a flat black bar next to image content,
# so a bar pixel is any pixel at or below this level; content sits at the fill value.
BLACK_BAR_MAX_CHANNEL = 8
# The shared overlay pill composites 160/255 black over the frame, leaving a
# surface far below the fill, while the timestamp ink stays far above it.
PILL_SURFACE_MAX_CHANNEL = 100
TIMESTAMP_INK_MIN_CHANNEL = 200
# The day-dial pie is amber (255, 196, 64): no greyscale pill or timestamp pixel
# clears both the red floor and the red-over-blue dominance.
DIAL_AMBER_MIN_RED = 180
DIAL_AMBER_MIN_RED_MINUS_BLUE = 60

# Every test here drives the real media toolchain, so a missing binary has to fail the
# module instead of quietly degrading into a green run.
REQUIRED_MEDIA_TOOLS: tuple[str, ...] = ("ffmpeg", "ffprobe")
# A flat colour survives yuv420p round-tripping and encoder ringing within a level or
# two, so this pins rendered colour without pinning encoder internals.
ENCODED_COLOUR_TOLERANCE = 4.0
# Every pad style keeps a column mean below this level while the sharp foreground carries
# the uniform 140 source fill, so the midpoint separates bars from content in any mode.
FOREGROUND_MIN_COLUMN_MEAN = 100.0
# Orientation 6 turns the stored 320x180 frame into the portrait 180x320: fitting that to
# the 180 px canvas height scales by 180 / 320, so the conformed portrait is
# round(180 * 180 / 320) = 101 content columns wide and the pillarbox fills the rest.
PORTRAIT_CONTENT_WIDTH = 101
# The CLI log format renders the level name first, so every WARNING line starts with it.
WARNING_LINE_PREFIX = "WARNING: "
# The bar labels are the only evidence of rendered progress inside captured bytes.
PASS1_PROGRESS_LABEL = "Pass 1"
PASS2_PROGRESS_LABEL = "Pass 2"
# tqdm rewrites a single line in place, so a rendering bar always emits a carriage return.
PROGRESS_CARRIAGE_RETURN = b"\r"
# Neither tqdm nor the diagnostic handler emits ANSI escapes, so any escape byte is
# progress control output that belongs on an interactive terminal only.
PROGRESS_ESCAPE_BYTE = b"\x1b"
# One read yields a whole rendered bar line, and a silent pseudo-terminal means a wedged
# child rather than a slow one, so the drain must never wait forever.
PTY_READ_BYTE_COUNT = 8192
PTY_READ_TIMEOUT_SECONDS = 60.0
# An explicit terminal geometry keeps tqdm's rendered line width deterministic.
PTY_TERMINAL_ROWS = 24
PTY_TERMINAL_COLUMNS = 80
# The sequences here are tiny, so a child that outlives this bound is hung, not busy.
SUBPROCESS_TIMEOUT_SECONDS = 120.0
# A child interpreter must not leave byte-compiled caches inside the repository.
NO_BYTECODE_ENVIRONMENT_FLAG = "PYTHONDONTWRITEBYTECODE"


@pytest.fixture(scope="module", autouse=True)
def require_media_tools() -> None:
    """Fail the module when the media toolchain it drives is not on `PATH`."""
    missing_media_tools = [
        media_tool for media_tool in REQUIRED_MEDIA_TOOLS if shutil.which(media_tool) is None
    ]
    if missing_media_tools:
        pytest.fail(f"required media tools are missing from PATH: {', '.join(missing_media_tools)}")


def _probe_video(video_path: pathlib.Path) -> dict[str, typing.Any]:
    """Return ffprobe's JSON view of one video's streams and container format."""
    completed = subprocess.run(
        (*FFPROBE_ARGUMENTS, str(video_path)),
        capture_output=True,
        text=True,
        check=True,
    )
    probed_document: object = json.loads(completed.stdout)
    assert isinstance(probed_document, dict)
    return probed_document


def _mp4_top_level_box_offsets(video_path: pathlib.Path) -> dict[str, int]:
    """Return the byte offset of every top-level MP4 box, keyed by its four-letter type."""
    file_bytes = video_path.read_bytes()
    box_offsets: dict[str, int] = {}
    offset = 0
    while offset + BOX_HEADER_BYTES <= len(file_bytes):
        box_size, box_type = struct.unpack(">I4s", file_bytes[offset : offset + BOX_HEADER_BYTES])
        header_bytes = BOX_HEADER_BYTES
        if box_size == LARGESIZE_BOX_SIZE:
            box_size = struct.unpack(
                ">Q",
                file_bytes[offset + BOX_HEADER_BYTES : offset + LARGESIZE_HEADER_BYTES],
            )[0]
            header_bytes = LARGESIZE_HEADER_BYTES
        box_offsets[box_type.decode("latin-1")] = offset
        if box_size < header_bytes:
            break
        offset += box_size
    return box_offsets


def _decode_video_frames(
    video_path: pathlib.Path,
    frame_indices: tuple[int, ...],
    width: int,
    height: int,
) -> list[bytes]:
    """Decode exactly the requested zero-based frame numbers into raw rgb24 payloads."""
    # The comma inside `eq(n,V)` separates the filter's arguments, so it must be escaped.
    select_expression = "+".join(f"eq(n\\,{index})" for index in frame_indices)
    completed = subprocess.run(
        (
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"select={select_expression}",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ),
        capture_output=True,
        check=True,
    )
    frame_byte_count = width * height * RGB_CHANNEL_COUNT
    return [
        completed.stdout[start : start + frame_byte_count]
        for start in range(0, len(completed.stdout), frame_byte_count)
    ]


def _rgb_pixel(frame_bytes: bytes, width: int, x: int, y: int) -> tuple[int, int, int]:
    """Return one pixel of a raw rgb24 frame."""
    start = (y * width + x) * RGB_CHANNEL_COUNT
    return (frame_bytes[start], frame_bytes[start + 1], frame_bytes[start + 2])


@dataclasses.dataclass(frozen=True, slots=True)
class _PixelRegion:
    """Describe the half-open pixel bounds of one rectangular frame region."""

    left: int
    top: int
    right: int
    bottom: int


@dataclasses.dataclass(frozen=True, slots=True)
class _PtyRun:
    """Carry the exit status and `stderr` bytes of one pseudo-terminal CLI run."""

    exit_code: int
    stderr_bytes: bytes


def _mean_rgb_channels(
    frame_bytes: bytes, width: int, region: _PixelRegion
) -> tuple[float, float, float]:
    """Return the mean of each sRGB channel over one region of a raw rgb24 frame."""
    channel_totals = [0, 0, 0]
    pixel_count = 0
    for y in range(region.top, region.bottom):
        for x in range(region.left, region.right):
            start = (y * width + x) * RGB_CHANNEL_COUNT
            for channel_index in range(RGB_CHANNEL_COUNT):
                channel_totals[channel_index] += frame_bytes[start + channel_index]
            pixel_count += 1
    return (
        channel_totals[0] / pixel_count,
        channel_totals[1] / pixel_count,
        channel_totals[2] / pixel_count,
    )


def _mean_rgb(frame_bytes: bytes, width: int, region: _PixelRegion) -> float:
    """Return the mean channel value of one region of a raw rgb24 frame."""
    channel_means = _mean_rgb_channels(frame_bytes, width, region)
    return sum(channel_means) / RGB_CHANNEL_COUNT


def _cli_process_environment() -> dict[str, str]:
    """Return the child environment with byte-code writing disabled."""
    return {**os.environ, NO_BYTECODE_ENVIRONMENT_FLAG: "1"}


def _cli_subprocess_arguments(cli_arguments: list[str]) -> list[str]:
    """Return the child command that runs one CLI invocation."""
    return [sys.executable, "-m", "i2v", *cli_arguments]


def _run_cli_with_piped_streams(cli_arguments: list[str]) -> subprocess.CompletedProcess[bytes]:
    """Run one CLI invocation with both console streams redirected into pipes."""
    return subprocess.run(
        _cli_subprocess_arguments(cli_arguments),
        capture_output=True,
        check=False,
        env=_cli_process_environment(),
        timeout=SUBPROCESS_TIMEOUT_SECONDS,
    )


def _drain_pty_master(master_fd: int) -> bytes:
    """Read a pseudo-terminal master until the child closes its side of the terminal."""
    captured_bytes = bytearray()
    while True:
        readable_descriptors, _, _ = select.select([master_fd], [], [], PTY_READ_TIMEOUT_SECONDS)
        if not readable_descriptors:
            raise TimeoutError("the CLI stopped writing to its pseudo-terminal")
        try:
            chunk = os.read(master_fd, PTY_READ_BYTE_COUNT)
        except OSError:
            # macOS reports a closed master as EIO instead of a zero-length read.
            break
        if not chunk:
            break
        captured_bytes.extend(chunk)
    return bytes(captured_bytes)


def _run_cli_with_pty_stderr(cli_arguments: list[str]) -> _PtyRun:
    """Run one CLI invocation with `stderr` attached to a pseudo-terminal.

    The parent closes its own `slave_fd` immediately after spawning: an open slave
    descriptor in the parent keeps the master from ever reporting end-of-file, so
    draining first would deadlock on macOS.
    """
    master_fd, slave_fd = pty.openpty()
    fcntl.ioctl(
        slave_fd,
        termios.TIOCSWINSZ,
        struct.pack("HHHH", PTY_TERMINAL_ROWS, PTY_TERMINAL_COLUMNS, 0, 0),
    )
    process = subprocess.Popen(
        _cli_subprocess_arguments(cli_arguments),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=slave_fd,
        env=_cli_process_environment(),
    )
    os.close(slave_fd)
    try:
        stderr_bytes = _drain_pty_master(master_fd)
        exit_code = process.wait(timeout=SUBPROCESS_TIMEOUT_SECONDS)
    finally:
        os.close(master_fd)
        if process.poll() is None:
            process.kill()
            process.wait()
    return _PtyRun(exit_code=exit_code, stderr_bytes=stderr_bytes)


@pytest.mark.parametrize(
    ("image_files", "expected_english_summary", "expected_german_summary"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "JPEG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "JPEG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            """Image Sequence: 2 Source Images, 0 skipped
Span: Wed 2024-05-01 08:00 -> Wed 2024-05-01 08:10
Capture Cadence: 10m (inferred)
Temporal Gaps: 0
Output Resolution: 320x180, mismatched frames: 0
Exposure Normalization: disabled
Total Video Frames: 2
Playback Duration: 1s
""",
            """Image Sequence: 2 Source Images, 0 skipped
Span: Mi 01.05.2024 08:00 -> Mi 01.05.2024 08:10
Capture Cadence: 10m (inferred)
Temporal Gaps: 0
Output Resolution: 320x180, mismatched frames: 0
Exposure Normalization: disabled
Total Video Frames: 2
Playback Duration: 1s
""",
            id="two-image-sub-second-playback-floor",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "JPEG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "JPEG",
                    {},
                    {0x9003: "2024:05:01 08:05:00"},
                ),
                (
                    "IMG_0003.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "JPEG",
                    {},
                    {0x9003: "2024:05:01 08:35:00"},
                ),
            ),
            """Image Sequence: 3 Source Images, 0 skipped
Span: Wed 2024-05-01 08:00 -> Wed 2024-05-01 08:35
Capture Cadence: 17m 30s (inferred)
Temporal Gaps: 1
  before frame 3: Wed 2024-05-01 08:05 -> Wed 2024-05-01 08:35, skipped 30m
Output Resolution: 320x180, mismatched frames: 0
Exposure Normalization: disabled
Total Video Frames: 23
Playback Duration: 2s
""",
            """Image Sequence: 3 Source Images, 0 skipped
Span: Mi 01.05.2024 08:00 -> Mi 01.05.2024 08:35
Capture Cadence: 17m 30s (inferred)
Temporal Gaps: 1
  before frame 3: Mi 01.05.2024 08:05 -> Mi 01.05.2024 08:35, skipped 30m
Output Resolution: 320x180, mismatched frames: 0
Exposure Normalization: disabled
Total Video Frames: 23
Playback Duration: 2s
""",
            id="three-image-gap-with-second-scale-playback",
        ),
    ],
)
def test_dry_run_reports_the_sequence_in_both_languages_without_writing_a_video(
    image_files: tuple[ImageFileFixture, ...],
    expected_english_summary: str,
    expected_german_summary: str,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())

    english_exit_code = main([str(input_dir), "--dry-run", "--lang", "en"])
    english_capture = capsys.readouterr()
    german_exit_code = main([str(input_dir), "--dry-run", "--lang", "de"])
    german_capture = capsys.readouterr()

    assert english_exit_code == 0
    assert german_exit_code == 0
    # The report floors Playback Duration to whole seconds: the two-image case plans
    # 0.2 s and prints "1s", while the three-image case plans 2.3 s and prints "2s", so
    # these literals pin the floor and the unfloored value side by side.
    assert english_capture.out == expected_english_summary
    assert german_capture.out == expected_german_summary
    assert english_capture.err == ""
    assert german_capture.err == ""
    assert english_capture.out != german_capture.out
    assert list(tmp_path.rglob("*.mp4")) == []


@pytest.mark.parametrize(
    ("image_files", "expected_width", "expected_height", "expected_frame_count"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    (180, 320),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:00:00", 0x829A: 1 / 30, 0x829D: 2.8, 0x8827: 800},
                ),
                (
                    "IMG_0002.JPG",
                    (180, 320),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:05:00", 0x829A: 1 / 125, 0x829D: 8.0, 0x8827: 100},
                ),
                (
                    "IMG_0003.JPG",
                    (180, 320),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:10:00", 0x829A: 1 / 1000, 0x829D: 11.0, 0x8827: 200},
                ),
                (
                    "IMG_0004.JPG",
                    (180, 320),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:35:00", 0x829A: 1 / 125, 0x829D: 8.0, 0x8827: 100},
                ),
            ),
            SMALL_CANVAS_WIDTH,
            SMALL_CANVAS_HEIGHT,
            4 + 1 * max(1, round(2.0 * 10)),
            id="oriented-exposure-varied-sequence-with-one-gap",
        ),
    ],
)
def test_h264_pipeline_emits_oriented_normalized_frames_with_gap_slates(
    image_files: tuple[ImageFileFixture, ...],
    expected_width: int,
    expected_height: int,
    expected_frame_count: int,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    output_path = tmp_path / "time-lapse.mp4"

    exit_code = main(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--resolution",
            f"{expected_width}x{expected_height}",
            "--normalize-exposure",
            "--gap-mode",
            "slate",
            "--timestamp-position",
            "bottom-left",
            "--dial-position",
            "bottom-left",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Temporal Gaps: 1" in captured.out
    assert f"Total Video Frames: {expected_frame_count}" in captured.out
    probed_video = _probe_video(output_path)
    streams = probed_video["streams"]
    assert [stream["codec_type"] for stream in streams] == ["video"]
    video_stream = streams[0]
    assert video_stream["codec_name"] == "h264"
    assert video_stream["pix_fmt"] == "yuv420p"
    assert video_stream["width"] == expected_width
    assert video_stream["height"] == expected_height
    assert int(video_stream["nb_frames"]) == expected_frame_count
    box_offsets = _mp4_top_level_box_offsets(output_path)
    assert BOX_TYPE_MOOV in box_offsets, f"no top-level {BOX_TYPE_MOOV} box in {output_path}"
    assert BOX_TYPE_MDAT in box_offsets, f"no top-level {BOX_TYPE_MDAT} box in {output_path}"
    assert box_offsets[BOX_TYPE_MOOV] < box_offsets[BOX_TYPE_MDAT]

    # The slate follows the three source frames that precede the 25-minute gap.
    source_frame, first_slate_frame = _decode_video_frames(
        output_path,
        (0, 3),
        expected_width,
        expected_height,
    )
    for corner_x, corner_y in (
        (0, 0),
        (expected_width - 1, 0),
        (0, expected_height - 1),
        (expected_width - 1, expected_height - 1),
    ):
        assert _rgb_pixel(first_slate_frame, expected_width, corner_x, corner_y) == (20, 20, 20)

    un_normalized_path = tmp_path / "time-lapse-plain.mp4"
    plain_exit_code = main(
        [
            str(input_dir),
            "-o",
            str(un_normalized_path),
            "--resolution",
            f"{expected_width}x{expected_height}",
            "--gap-mode",
            "slate",
            "--timestamp-position",
            "bottom-left",
            "--dial-position",
            "bottom-left",
        ]
    )
    assert plain_exit_code == 0
    (un_normalized_frame,) = _decode_video_frames(
        un_normalized_path,
        (0,),
        expected_width,
        expected_height,
    )
    # Frame 0 of the plain run is a Source Image, not a Gap Slate: both overlays
    # share the bottom-left corner, so that quadrant must carry the darkened pill
    # surface, the white timestamp ink, and the amber day-dial sector, while the
    # opposite top-right quadrant stays at the untouched uniform fill.
    bottom_left_pixels = [
        _rgb_pixel(un_normalized_frame, expected_width, x, y)
        for y in range(expected_height // 2, expected_height)
        for x in range(expected_width // 2)
    ]
    assert any(max(pixel) < PILL_SURFACE_MAX_CHANNEL for pixel in bottom_left_pixels)
    assert any(min(pixel) > TIMESTAMP_INK_MIN_CHANNEL for pixel in bottom_left_pixels)
    assert any(
        pixel[0] > DIAL_AMBER_MIN_RED and pixel[0] - pixel[2] > DIAL_AMBER_MIN_RED_MINUS_BLUE
        for pixel in bottom_left_pixels
    )
    top_right_pixels = [
        _rgb_pixel(un_normalized_frame, expected_width, x, y)
        for y in range(expected_height // 2)
        for x in range(expected_width // 2, expected_width)
    ]
    assert all(pixel == (140, 140, 140) for pixel in top_right_pixels)
    # The sample region sits in the top-right, clear of the bottom-left overlay pill.
    overlay_free_region = _PixelRegion(left=252, top=12, right=308, bottom=60)
    normalized_mean = _mean_rgb(source_frame, expected_width, overlay_free_region)
    un_normalized_mean = _mean_rgb(un_normalized_frame, expected_width, overlay_free_region)
    assert normalized_mean < un_normalized_mean


@pytest.mark.parametrize(
    (
        "image_files",
        "pad_arguments",
        "expected_bar_rgb",
        "expected_content_width",
    ),
    [
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            (),
            # The default blur backdrop is the frame darkened to 95/255, so the uniform
            # 140 fill lands at 52: above the black-bar level and below the fill itself.
            # A flat fill is invariant under the Gaussian blur, so this row proves the
            # darkened backdrop reaches the encoded output while the exact blur geometry
            # and radius stay pinned by the pixel-exact reference in `tests/test_conform.py`.
            (52, 52, 52),
            PORTRAIT_CONTENT_WIDTH,
            id="default-blur-backdrop-bars",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            ("--pad-mode", "color"),
            # An explicit color mode keeps the default #000000 fill instead of a backdrop.
            (0, 0, 0),
            PORTRAIT_CONTENT_WIDTH,
            id="explicit-color-mode-black-bars",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.JPG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (140, 140, 140),
                    "JPEG",
                    {0x0112: 6},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            # A pad colour without a pad mode implies solid bars in that exact colour.
            ("--pad-color", "#204080"),
            (32, 64, 128),
            PORTRAIT_CONTENT_WIDTH,
            id="custom-pad-color-bars",
        ),
    ],
)
def test_orientation_rotates_the_source_before_padding_onto_a_landscape_canvas(
    image_files: tuple[ImageFileFixture, ...],
    pad_arguments: tuple[str, ...],
    expected_bar_rgb: tuple[int, int, int],
    expected_content_width: int,
    tmp_path: pathlib.Path,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    output_path = tmp_path / "time-lapse.mp4"

    exit_code = main(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
            "--no-timestamp",
            "--no-day-dial",
            *pad_arguments,
        ]
    )

    assert exit_code == 0
    assert int(_probe_video(output_path)["streams"][0]["nb_frames"]) == len(image_files)
    (frame,) = _decode_video_frames(
        output_path,
        (0,),
        SMALL_CANVAS_WIDTH,
        SMALL_CANVAS_HEIGHT,
    )
    column_means = [
        _mean_rgb(
            frame,
            SMALL_CANVAS_WIDTH,
            _PixelRegion(left=column, top=0, right=column + 1, bottom=SMALL_CANVAS_HEIGHT),
        )
        for column in range(SMALL_CANVAS_WIDTH)
    ]
    foreground_columns = [
        column for column, mean in enumerate(column_means) if mean >= FOREGROUND_MIN_COLUMN_MEAN
    ]

    # Rotated to portrait before conforming, the frame is pillarboxed: equal-width bars on
    # both sides, the exact portrait content width between them, and a bar-free centre
    # column where the portrait reaches the top and bottom canvas edges.
    assert len(foreground_columns) == expected_content_width
    left_bar_width = foreground_columns[0]
    right_bar_width = SMALL_CANVAS_WIDTH - 1 - foreground_columns[-1]
    assert left_bar_width > 0
    assert right_bar_width > 0
    # Bars plus content must tile the canvas exactly, so a shifted or clipped foreground
    # can never satisfy the width and symmetry checks together by accident.
    assert left_bar_width + expected_content_width + right_bar_width == SMALL_CANVAS_WIDTH
    assert abs(left_bar_width - right_bar_width) <= 1
    assert max(_rgb_pixel(frame, SMALL_CANVAS_WIDTH, SMALL_CANVAS_WIDTH // 2, 0)) > (
        BLACK_BAR_MAX_CHANNEL
    )
    assert (
        max(_rgb_pixel(frame, SMALL_CANVAS_WIDTH, SMALL_CANVAS_WIDTH // 2, SMALL_CANVAS_HEIGHT - 1))
        > BLACK_BAR_MAX_CHANNEL
    )

    # The bars are sampled well inside each bar, clear of the canvas edge and of the
    # foreground boundary where chroma subsampling bleeds one colour into the other.
    bar_sample_inset = 4
    bar_row_top = SMALL_CANVAS_HEIGHT // 4
    bar_row_bottom = SMALL_CANVAS_HEIGHT - SMALL_CANVAS_HEIGHT // 4
    left_bar_means = _mean_rgb_channels(
        frame,
        SMALL_CANVAS_WIDTH,
        _PixelRegion(
            left=left_bar_width // 4,
            top=bar_row_top,
            right=left_bar_width - bar_sample_inset,
            bottom=bar_row_bottom,
        ),
    )
    right_bar_means = _mean_rgb_channels(
        frame,
        SMALL_CANVAS_WIDTH,
        _PixelRegion(
            left=SMALL_CANVAS_WIDTH - right_bar_width + bar_sample_inset,
            top=bar_row_top,
            right=SMALL_CANVAS_WIDTH - right_bar_width // 4,
            bottom=bar_row_bottom,
        ),
    )
    for bar_means in (left_bar_means, right_bar_means):
        for bar_channel_mean, expected_channel in zip(bar_means, expected_bar_rgb, strict=True):
            assert abs(bar_channel_mean - expected_channel) <= ENCODED_COLOUR_TOLERANCE

    # The portrait foreground itself must stay sharp at the source fill, never picking up
    # the darkened backdrop that fills the bars beside it.
    foreground_mean = _mean_rgb(
        frame,
        SMALL_CANVAS_WIDTH,
        _PixelRegion(
            left=left_bar_width + expected_content_width // 4,
            top=bar_row_top,
            right=left_bar_width + 3 * (expected_content_width // 4),
            bottom=bar_row_bottom,
        ),
    )
    assert abs(foreground_mean - 140) <= ENCODED_COLOUR_TOLERANCE
    for bar_means in (left_bar_means, right_bar_means):
        assert sum(bar_means) / RGB_CHANNEL_COUNT < foreground_mean


@pytest.mark.parametrize(
    ("image_files", "expected_frame_count"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (30, 60, 90),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (40, 70, 100),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:05:00"},
                ),
                (
                    "IMG_0003.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (50, 80, 110),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:35:00"},
                ),
            ),
            3,
            id="three-image-sequence-with-stitched-gap",
        ),
    ],
)
def test_h265_pipeline_tags_hevc_and_stitches_across_gaps(
    image_files: tuple[ImageFileFixture, ...],
    expected_frame_count: int,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    output_path = tmp_path / "time-lapse.mp4"

    exit_code = main(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--codec",
            "h265",
            "--gap-mode",
            "none",
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Temporal Gaps: 1" in captured.out
    video_stream = _probe_video(output_path)["streams"][0]
    assert video_stream["codec_name"] == "hevc"
    assert video_stream["codec_tag_string"] == "hvc1"
    assert int(video_stream["nb_frames"]) == expected_frame_count


@pytest.mark.parametrize(
    ("image_files", "sentinel_bytes"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (20, 30, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            b"pre-existing video placeholder",
            id="existing-output-replaced-on-request",
        ),
    ],
)
def test_overwrite_replaces_an_existing_output_with_a_valid_video(
    image_files: tuple[ImageFileFixture, ...],
    sentinel_bytes: bytes,
    tmp_path: pathlib.Path,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    output_path = tmp_path / "time-lapse.mp4"
    output_path.write_bytes(sentinel_bytes)

    refused_exit_code = main(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
        ]
    )

    assert refused_exit_code == 2
    assert output_path.read_bytes() == sentinel_bytes

    exit_code = main(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--overwrite",
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
        ]
    )

    assert exit_code == 0
    video_stream = _probe_video(output_path)["streams"][0]
    assert video_stream["codec_name"] == "h264"
    assert video_stream["width"] == SMALL_CANVAS_WIDTH
    assert video_stream["height"] == SMALL_CANVAS_HEIGHT
    assert int(video_stream["nb_frames"]) == len(image_files)


@pytest.mark.parametrize(
    "image_files",
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (321, SMALL_CANVAS_HEIGHT),
                    (20, 30, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:05:00"},
                ),
            ),
            id="ratios-within-half-a-percent",
        ),
    ],
)
def test_aspect_mismatch_fail_encodes_a_sequence_within_the_tolerance(
    image_files: tuple[ImageFileFixture, ...],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    output_path = tmp_path / "time-lapse.mp4"

    exit_code = main(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--resolution",
            "original",
            "--aspect-mismatch",
            "fail",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "mismatched frames: 0" in captured.out
    video_stream = _probe_video(output_path)["streams"][0]
    assert video_stream["codec_name"] == "h264"
    assert video_stream["width"] == SMALL_CANVAS_WIDTH
    assert video_stream["height"] == SMALL_CANVAS_HEIGHT


@pytest.mark.parametrize(
    ("image_files", "sentinel_bytes"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (20, 30, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            b"pre-existing video placeholder",
            id="existing-output-protected",
        ),
    ],
)
def test_existing_output_without_overwrite_exits_with_two_and_stays_untouched(
    image_files: tuple[ImageFileFixture, ...],
    sentinel_bytes: bytes,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    output_path = tmp_path / "time-lapse.mp4"
    output_path.write_bytes(sentinel_bytes)

    exit_code = main([str(input_dir), "-o", str(output_path)])
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "--overwrite" in captured.err
    assert captured.out == ""
    assert "Traceback" not in captured.err
    assert output_path.read_bytes() == sentinel_bytes


@pytest.mark.parametrize(
    ("image_files", "corrupt_relative_path"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:20:00"},
                ),
            ),
            "IMG_0002.PNG",
            id="broken-chunk-header-with-intact-image-header",
        ),
    ],
)
def test_structurally_corrupt_image_fails_fast_and_is_skipped_on_request(
    image_files: tuple[ImageFileFixture, ...],
    corrupt_relative_path: str,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    corrupt_path = input_dir / corrupt_relative_path
    corrupt_bytes = bytearray(corrupt_path.read_bytes())
    # A zero IDAT chunk length keeps signature, IHDR, and Exif readable while the
    # chunk header itself is invalid, so only the pixel decode fails.
    idat_type_offset = corrupt_bytes.find(b"IDAT")
    struct.pack_into(">I", corrupt_bytes, idat_type_offset - 4, 0)
    corrupt_path.write_bytes(bytes(corrupt_bytes))

    fail_fast_exit_code = main(
        [
            str(input_dir),
            "-o",
            str(tmp_path / "fail-fast.mp4"),
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
        ]
    )
    fail_fast_capture = capsys.readouterr()

    assert fail_fast_exit_code == 1
    assert str(corrupt_path) in fail_fast_capture.err
    assert "Traceback" not in fail_fast_capture.err
    assert not (tmp_path / "fail-fast.mp4").exists()

    skip_exit_code = main(
        [
            str(input_dir),
            "-o",
            str(tmp_path / "skip-invalid.mp4"),
            "--skip-invalid",
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
        ]
    )
    skip_capture = capsys.readouterr()

    assert skip_exit_code == 0
    slate_frames_per_gap = max(1, round(2.0 * 10))
    expected_frame_count = 2 + 1 * slate_frames_per_gap
    assert (
        f"Encoded {expected_frame_count} Video Frames "
        f"(2 source, {slate_frames_per_gap} gap slate, 1 skipped)"
    ) in skip_capture.err
    video_stream = _probe_video(tmp_path / "skip-invalid.mp4")["streams"][0]
    assert int(video_stream["nb_frames"]) == expected_frame_count


@pytest.mark.parametrize(
    ("image_files", "truncated_relative_path", "retained_prefix_bytes"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:20:00"},
                ),
            ),
            "IMG_0002.PNG",
            # Keeps the signature, IHDR, and Exif chunk while cutting the IDAT scan data.
            200,
            id="truncated-pixel-stream-with-readable-header",
        ),
    ],
)
def test_truncated_pixel_stream_fails_fast_and_is_skipped_on_request(
    image_files: tuple[ImageFileFixture, ...],
    truncated_relative_path: str,
    retained_prefix_bytes: int,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    truncated_path = input_dir / truncated_relative_path
    truncated_path.write_bytes(truncated_path.read_bytes()[:retained_prefix_bytes])

    fail_fast_exit_code = main(
        [
            str(input_dir),
            "-o",
            str(tmp_path / "fail-fast.mp4"),
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
        ]
    )
    fail_fast_capture = capsys.readouterr()

    assert fail_fast_exit_code == 1
    assert str(truncated_path) in fail_fast_capture.err
    assert "Traceback" not in fail_fast_capture.err
    assert not (tmp_path / "fail-fast.mp4").exists()

    skip_exit_code = main(
        [
            str(input_dir),
            "-o",
            str(tmp_path / "skip-invalid.mp4"),
            "--skip-invalid",
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
        ]
    )
    skip_capture = capsys.readouterr()

    assert skip_exit_code == 0
    assert "Image Sequence: 3 Source Images, 0 skipped" in skip_capture.out
    slate_frames_per_gap = max(1, round(2.0 * 10))
    expected_frame_count = 2 + 1 * slate_frames_per_gap
    assert (
        f"Encoded {expected_frame_count} Video Frames "
        f"(2 source, {slate_frames_per_gap} gap slate, 1 skipped)"
    ) in skip_capture.err
    video_stream = _probe_video(tmp_path / "skip-invalid.mp4")["streams"][0]
    assert int(video_stream["nb_frames"]) == expected_frame_count


@pytest.mark.parametrize(
    "image_files",
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
            ),
            id="single-valid-image",
        ),
    ],
)
def test_fewer_than_two_valid_images_exits_with_one(
    image_files: tuple[ImageFileFixture, ...],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())

    exit_code = main([str(input_dir), "-o", str(tmp_path / "time-lapse.mp4")])
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "at least 2 valid Source Images are required, received 1" in captured.err
    assert captured.out == ""
    assert list(tmp_path.rglob("*.mp4")) == []


@pytest.mark.parametrize(
    "image_files",
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (20, 30, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:05:00"},
                ),
                (
                    "IMG_0003.PNG",
                    (400, 400),
                    (30, 40, 50),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            id="square-frame-in-landscape-sequence",
        ),
    ],
)
def test_aspect_mismatch_fail_aborts_a_genuinely_mismatched_sequence(
    image_files: tuple[ImageFileFixture, ...],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())

    exit_code = main(
        [
            str(input_dir),
            "-o",
            str(tmp_path / "time-lapse.mp4"),
            "--aspect-mismatch",
            "fail",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "Source Images deviating from the target aspect ratio" in captured.err
    assert captured.out == ""
    assert list(tmp_path.rglob("*.mp4")) == []


@pytest.mark.parametrize(
    "image_files",
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:03 22:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:03 23:00:00"},
                ),
                (
                    "IMG_0003.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:04 00:00:00"},
                ),
                (
                    "IMG_0004.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:04 03:00:00"},
                ),
                (
                    "IMG_0005.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:04 04:00:00"},
                ),
                (
                    "IMG_0006.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:04 05:00:00"},
                ),
                (
                    "IMG_0007.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:04 13:00:00"},
                ),
                (
                    "IMG_0008.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:04 23:00:00"},
                ),
                (
                    "IMG_0009.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:05 22:00:00"},
                ),
                (
                    "IMG_0010.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:05 23:00:00"},
                ),
                (
                    "IMG_0011.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 00:00:00"},
                ),
                (
                    "IMG_0012.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 01:00:00"},
                ),
                (
                    "IMG_0013.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 02:00:00"},
                ),
                (
                    "IMG_0014.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 03:00:00"},
                ),
                (
                    "IMG_0015.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 04:00:00"},
                ),
                (
                    "IMG_0016.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 05:00:00"},
                ),
                (
                    "IMG_0017.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 09:00:00"},
                ),
                (
                    "IMG_0018.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 21:00:00"},
                ),
                (
                    "IMG_0019.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 22:00:00"},
                ),
                (
                    "IMG_0020.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:06 23:00:00"},
                ),
                (
                    "IMG_0021.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:07 00:00:00"},
                ),
                (
                    "IMG_0022.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:07 06:00:00"},
                ),
            ),
            id="fri-mon-midnight-windows-with-one-in-window-outage",
        ),
    ],
)
def test_capture_windows_retain_their_schedule_and_stitch_across_excluded_spans(
    image_files: tuple[ImageFileFixture, ...],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    output_path = tmp_path / "time-lapse.mp4"

    exit_code = main(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
            "--take-window",
            "fri-mon 22:00-06:00",
            "--skip-window",
            "sat 22:00-06:00",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err.count(WARNING_LINE_PREFIX) == 0
    # A weekday range owns one night per listed day, starting at its own 22:00: `fri-mon`
    # therefore covers Fri 22:00 -> Sat 06:00, Sat 22:00 -> Sun 06:00, Sun 22:00 -> Mon
    # 06:00 and Mon 22:00 -> Tue 06:00, and the skip window drops the Saturday-owned night.
    # Seventeen of the twenty-two files fall inside that schedule; five do not: Saturday
    # 13:00 and Monday 09:00 (outside every window), Saturday 23:00 (skip window), Monday
    # 21:00 (before the Monday-owned start) and Tuesday 06:00 (its half-open end).
    assert "Image Sequence: 17 Source Images, 0 skipped, 5 filtered" in captured.out
    assert "Capture Windows: take: fri-mon 22:00-06:00; skip: sat 22:00-06:00" in captured.out
    # The span only reaches Tuesday once the Monday-owned night is retained, which is the
    # one stretch that the range's closing day alone can include.
    assert "Span: Fri 2024-05-03 22:00 -> Tue 2024-05-07 00:00" in captured.out
    assert "Capture Cadence: 1h (inferred)" in captured.out
    # Only the Saturday 00:00 -> 03:00 camera outage is a Temporal Gap: both jumps into a
    # later night (Saturday 05:00 -> Sunday 22:00 and Monday 05:00 -> Monday 22:00) spend
    # one active hour, so the excluded spans stitch seamlessly without a Gap Slate.
    assert "Temporal Gaps: 1" in captured.out
    assert (
        "  before frame 4: Sat 2024-05-04 00:00 -> Sat 2024-05-04 03:00, skipped 3h" in captured.out
    )
    # Seventeen Source Image frames plus a 2.0 s Gap Slate at 10 fps, so 20 Video Frames.
    assert "Total Video Frames: 37" in captured.out
    assert int(_probe_video(output_path)["streams"][0]["nb_frames"]) == 37
    (first_gap_slate_frame,) = _decode_video_frames(
        output_path,
        (3,),
        SMALL_CANVAS_WIDTH,
        SMALL_CANVAS_HEIGHT,
    )
    assert _rgb_pixel(first_gap_slate_frame, SMALL_CANVAS_WIDTH, 0, 0) == (20, 20, 20)


@pytest.mark.parametrize(
    ("take_window", "skip_window"),
    [
        pytest.param(
            "mon 22:00-06:00",
            "mon 22:00-06:00",
            id="skip-window-cancels-the-only-take-window",
        ),
    ],
)
def test_capture_windows_leaving_zero_active_minutes_fail_before_encoding(
    take_window: str,
    skip_window: str,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for relative_path, capture_timestamp in (
        ("IMG_0001.PNG", "2024:05:06 23:00:00"),
        ("IMG_0002.PNG", "2024:05:07 00:00:00"),
    ):
        image = PIL.Image.new(
            "RGB",
            (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
            (10, 20, 30),
        )
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: capture_timestamp}
        image.save(input_dir / relative_path, format="PNG", exif=exif.tobytes())

    exit_code = main(
        [
            str(input_dir),
            "-o",
            str(tmp_path / "time-lapse.mp4"),
            "--take-window",
            take_window,
            "--skip-window",
            skip_window,
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 1
    assert "zero active minutes in the week" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert list(tmp_path.rglob("*.mp4")) == []


@pytest.mark.parametrize(
    "conflicting_arguments",
    [
        pytest.param(
            ("--pad-color", "#112233", "--pad-mode", "blur"),
            id="pad-color-combined-with-explicit-blur-mode",
        ),
    ],
)
def test_pad_color_combined_with_an_explicit_blur_mode_fails_cli_validation(
    conflicting_arguments: tuple[str, ...],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for relative_path, capture_timestamp in (
        ("IMG_0001.PNG", "2024:05:01 08:00:00"),
        ("IMG_0002.PNG", "2024:05:01 08:10:00"),
    ):
        image = PIL.Image.new(
            "RGB",
            (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
            (10, 20, 30),
        )
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: capture_timestamp}
        image.save(input_dir / relative_path, format="PNG", exif=exif.tobytes())

    exit_code = main(
        [
            str(input_dir),
            "-o",
            str(tmp_path / "time-lapse.mp4"),
            *conflicting_arguments,
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "--pad-color must not be combined with an explicit --pad-mode blur" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert list(tmp_path.rglob("*.mp4")) == []


@pytest.mark.parametrize(
    "image_files",
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (200, 40, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00", 0x829A: 1 / 125, 0x829D: 8.0, 0x8827: 100},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (40, 200, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00", 0x829A: 1 / 1000, 0x829D: 8.0, 0x8827: 100},
                ),
                (
                    "IMG_0003.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (40, 40, 200),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:20:00", 0x829A: 1 / 125, 0x829D: 11.0, 0x8827: 400},
                ),
                (
                    "IMG_0004.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (200, 200, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:30:00", 0x829A: 1 / 250, 0x829D: 5.6, 0x8827: 200},
                ),
                (
                    "IMG_0005.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (40, 200, 200),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:40:00", 0x829A: 1 / 60, 0x829D: 4.0, 0x8827: 100},
                ),
                (
                    "IMG_0006.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (200, 40, 200),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:50:00", 0x829A: 1 / 500, 0x829D: 8.0, 0x8827: 800},
                ),
            ),
            id="exposure-varied-multi-colour-sequence",
        ),
    ],
)
def test_parallel_workers_render_the_same_frames_as_a_serial_run(
    image_files: tuple[ImageFileFixture, ...],
    tmp_path: pathlib.Path,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    serial_output_path = tmp_path / "serial.mp4"
    parallel_output_path = tmp_path / "parallel.mp4"

    serial_exit_code = main(
        [
            str(input_dir),
            "-o",
            str(serial_output_path),
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
            "--normalize-exposure",
            "--workers",
            "1",
        ]
    )
    parallel_exit_code = main(
        [
            str(input_dir),
            "-o",
            str(parallel_output_path),
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
            "--normalize-exposure",
            "--workers",
            "4",
        ]
    )

    assert serial_exit_code == 0
    assert parallel_exit_code == 0
    serial_stream = _probe_video(serial_output_path)["streams"][0]
    parallel_stream = _probe_video(parallel_output_path)["streams"][0]
    assert int(serial_stream["nb_frames"]) == 6
    assert int(parallel_stream["nb_frames"]) == 6
    assert (serial_stream["width"], serial_stream["height"]) == (
        SMALL_CANVAS_WIDTH,
        SMALL_CANVAS_HEIGHT,
    )
    assert (parallel_stream["width"], parallel_stream["height"]) == (
        SMALL_CANVAS_WIDTH,
        SMALL_CANVAS_HEIGHT,
    )
    frame_indices = tuple(range(len(image_files)))
    serial_frames = _decode_video_frames(
        serial_output_path,
        frame_indices,
        SMALL_CANVAS_WIDTH,
        SMALL_CANVAS_HEIGHT,
    )
    parallel_frames = _decode_video_frames(
        parallel_output_path,
        frame_indices,
        SMALL_CANVAS_WIDTH,
        SMALL_CANVAS_HEIGHT,
    )
    # Every Source Image carries its own fill and Timestamp Overlay, so identical decoded
    # frames also prove the parallel coordinator emitted them in sequence order.
    assert serial_frames == parallel_frames
    assert len(set(serial_frames)) == 6


@pytest.mark.parametrize(
    "image_files",
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (20, 30, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
                (
                    "IMG_0003.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (30, 40, 50),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:20:00"},
                ),
                (
                    "IMG_0004.PNG",
                    (400, 400),
                    (40, 50, 60),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:30:00"},
                ),
                (
                    "IMG_0005.PNG",
                    (400, 400),
                    (50, 60, 70),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:40:00"},
                ),
            ),
            id="two-square-frames-in-one-non-target-group",
        ),
    ],
)
def test_dry_run_reports_one_bounded_warning_per_mismatched_aspect_group(
    image_files: tuple[ImageFileFixture, ...],
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())

    exit_code = main(
        [
            str(input_dir),
            "--dry-run",
            "--aspect-mismatch",
            "pad",
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    # Both square frames share one non-target aspect-ratio group, so O(1) aggregation
    # reports a single WARNING carrying the group's count instead of one per frame.
    warning_lines = [
        error_line
        for error_line in captured.err.splitlines()
        if error_line.startswith(WARNING_LINE_PREFIX)
    ]
    assert len(warning_lines) == 1
    assert "aspect-ratio group 400x400: 2" in warning_lines[0]
    assert "mismatched frames: 2" in captured.out
    assert captured.out.startswith("Image Sequence: 5 Source Images, 0 skipped")
    assert WARNING_LINE_PREFIX not in captured.out
    assert "INFO: " not in captured.out
    # `capsys` redirects `stderr`, so no progress bar may touch it.
    assert PROGRESS_CARRIAGE_RETURN.decode() not in captured.err
    assert PROGRESS_ESCAPE_BYTE.decode() not in captured.err
    assert list(tmp_path.rglob("*.mp4")) == []


@pytest.mark.parametrize(
    "image_files",
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (20, 30, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            id="piped-streams-on-a-two-image-encode",
        ),
    ],
)
def test_redirected_console_streams_carry_no_progress_control_bytes(
    image_files: tuple[ImageFileFixture, ...],
    tmp_path: pathlib.Path,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    output_path = tmp_path / "time-lapse.mp4"

    completed = _run_cli_with_piped_streams(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
        ]
    )

    assert completed.returncode == 0
    assert completed.stdout.startswith(b"Image Sequence: ")
    assert b"Encoded" in completed.stderr
    assert PASS1_PROGRESS_LABEL.encode() not in completed.stderr
    assert PASS2_PROGRESS_LABEL.encode() not in completed.stderr
    assert PROGRESS_CARRIAGE_RETURN not in completed.stderr
    assert PROGRESS_ESCAPE_BYTE not in completed.stderr
    assert int(_probe_video(output_path)["streams"][0]["nb_frames"]) == 2


@pytest.mark.parametrize(
    ("image_files", "progress_arguments", "expected_progress_labels"),
    [
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (20, 30, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            (),
            (PASS1_PROGRESS_LABEL, PASS2_PROGRESS_LABEL),
            id="interactive-terminal-renders-both-pass-bars",
        ),
        pytest.param(
            (
                (
                    "IMG_0001.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (10, 20, 30),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:00:00"},
                ),
                (
                    "IMG_0002.PNG",
                    (SMALL_CANVAS_WIDTH, SMALL_CANVAS_HEIGHT),
                    (20, 30, 40),
                    "PNG",
                    {},
                    {0x9003: "2024:05:01 08:10:00"},
                ),
            ),
            ("--no-progress",),
            (),
            id="no-progress-suppresses-both-pass-bars",
        ),
    ],
)
def test_pty_stderr_renders_progress_bars_only_without_no_progress(
    image_files: tuple[ImageFileFixture, ...],
    progress_arguments: tuple[str, ...],
    expected_progress_labels: tuple[str, ...],
    tmp_path: pathlib.Path,
) -> None:
    input_dir = tmp_path / "candidate-input"
    input_dir.mkdir()
    for (
        relative_path,
        (width, height),
        fill_rgb,
        image_format,
        ifd0_tags,
        exif_tags,
    ) in image_files:
        image = PIL.Image.new("RGB", (width, height), fill_rgb)
        exif = PIL.Image.Exif()
        for tag_id, tag_value in ifd0_tags.items():
            exif[tag_id] = tag_value
        exif[PIL.ExifTags.IFD.Exif] = exif_tags
        image.save(input_dir / relative_path, format=image_format, exif=exif.tobytes())
    output_path = tmp_path / "time-lapse.mp4"

    pty_run = _run_cli_with_pty_stderr(
        [
            str(input_dir),
            "-o",
            str(output_path),
            "--resolution",
            f"{SMALL_CANVAS_WIDTH}x{SMALL_CANVAS_HEIGHT}",
            *progress_arguments,
        ]
    )

    assert pty_run.exit_code == 0
    rendered_labels = tuple(
        progress_label
        for progress_label in (PASS1_PROGRESS_LABEL, PASS2_PROGRESS_LABEL)
        if progress_label.encode() in pty_run.stderr_bytes
    )
    assert rendered_labels == expected_progress_labels
    assert int(_probe_video(output_path)["streams"][0]["nb_frames"]) == 2
