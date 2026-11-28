"""End-to-end smoke tests that drive the real CLI, ffmpeg, and ffprobe on synthetic media."""

import json
import pathlib
import struct
import subprocess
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


def _mean_rgb(
    frame_bytes: bytes, width: int, left: int, top: int, right: int, bottom: int
) -> float:
    """Return the mean channel value of a rectangular region of a raw rgb24 frame."""
    channel_total = 0
    channel_count = 0
    for y in range(top, bottom):
        for x in range(left, right):
            start = (y * width + x) * RGB_CHANNEL_COUNT
            channel_total += frame_bytes[start] + frame_bytes[start + 1] + frame_bytes[start + 2]
            channel_count += RGB_CHANNEL_COUNT
    return channel_total / channel_count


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
    # C-14: the report floors any sub-second plan to "1s", and the two-image case
    # plans 0.2 s, so this literal pins the floor; the three-image case plans 2.3 s
    # and reports "2s", covering the real duration value alongside it.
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
    normalized_mean = _mean_rgb(source_frame, expected_width, 252, 12, 308, 60)
    un_normalized_mean = _mean_rgb(un_normalized_frame, expected_width, 252, 12, 308, 60)
    assert normalized_mean < un_normalized_mean


@pytest.mark.parametrize(
    ("image_files", "expected_content_width"),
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
            # A 320x180 stored frame under Orientation 6 becomes the portrait frame
            # 180x320; fitting that to the 180 px canvas height gives
            # round(180 * 180 / 320) = 101 content columns, not a full canvas.
            101,
            id="landscape-stored-portrait-oriented-source",
        ),
    ],
)
def test_orientation_rotates_the_source_before_padding_onto_a_landscape_canvas(
    image_files: tuple[ImageFileFixture, ...],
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
    black_bar_columns = [
        all(
            max(_rgb_pixel(frame, SMALL_CANVAS_WIDTH, x, y)) <= BLACK_BAR_MAX_CHANNEL
            for y in range(SMALL_CANVAS_HEIGHT)
        )
        for x in range(SMALL_CANVAS_WIDTH)
    ]
    left_bar_width = 0
    while left_bar_width < SMALL_CANVAS_WIDTH and black_bar_columns[left_bar_width]:
        left_bar_width += 1
    right_bar_width = 0
    while (
        right_bar_width < SMALL_CANVAS_WIDTH
        and black_bar_columns[SMALL_CANVAS_WIDTH - 1 - right_bar_width]
    ):
        right_bar_width += 1

    # Rotated to portrait before conforming, the frame is pillarboxed: equal black
    # bars on the left and right, the exact portrait content width between them,
    # and no top or bottom bar where the centre column still carries content.
    assert left_bar_width > 0
    assert right_bar_width > 0
    assert abs(left_bar_width - right_bar_width) <= 1
    assert SMALL_CANVAS_WIDTH - left_bar_width - right_bar_width == expected_content_width
    assert max(_rgb_pixel(frame, SMALL_CANVAS_WIDTH, SMALL_CANVAS_WIDTH // 2, 0)) > (
        BLACK_BAR_MAX_CHANNEL
    )
    assert (
        max(_rgb_pixel(frame, SMALL_CANVAS_WIDTH, SMALL_CANVAS_WIDTH // 2, SMALL_CANVAS_HEIGHT - 1))
        > BLACK_BAR_MAX_CHANNEL
    )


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
