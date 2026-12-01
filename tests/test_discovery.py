"""Verify candidate discovery, header scanning, and invalid-file handling."""

import logging
import pathlib

import PIL.ExifTags
import PIL.Image
import pytest

import i2v._discovery
import i2v._exif
from i2v._discovery import discover_candidate_files, scan_source_images
from i2v._errors import InvalidImageError
from i2v._models import DiscoveredFile


def messages_at_level(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    """Return the formatted messages of every captured record at one log level."""
    return [record.getMessage() for record in caplog.records if record.levelno == level]


@pytest.mark.parametrize(
    ("relative_paths", "expected_relative_posix_paths"),
    [
        pytest.param(
            [
                "IMG_0001.JPG",
                "IMG_0002.jpg",
                "IMG_0003.JPEG",
                "IMG_0004.jpeg",
                "IMG_0005.TIF",
                "IMG_0006.tiff",
                "IMG_0007.WEBP",
                "IMG_0008.webp",
                "IMG_0009.PNG",
                "IMG_0010.png",
            ],
            [
                "IMG_0001.JPG",
                "IMG_0002.jpg",
                "IMG_0003.JPEG",
                "IMG_0004.jpeg",
                "IMG_0005.TIF",
                "IMG_0006.tiff",
                "IMG_0007.WEBP",
                "IMG_0008.webp",
                "IMG_0009.PNG",
                "IMG_0010.png",
            ],
            id="all-six-extensions-in-mixed-case",
        ),
        pytest.param(
            ["IMG_0001.JpEg", "IMG_0002.TiFf", "IMG_0003.PnG", "IMG_0004.WEbP"],
            ["IMG_0001.JpEg", "IMG_0002.TiFf", "IMG_0003.PnG", "IMG_0004.WEbP"],
            id="mixed-case-suffixes",
        ),
    ],
)
def test_discover_candidate_files_matches_extensions_case_insensitively(
    tmp_path: pathlib.Path,
    relative_paths: list[str],
    expected_relative_posix_paths: list[str],
) -> None:
    for relative_path in relative_paths:
        (tmp_path / relative_path).write_bytes(b"")

    discovered = discover_candidate_files(tmp_path)

    assert [candidate.relative_posix_path for candidate in discovered] == (
        expected_relative_posix_paths
    )
    assert [candidate.path for candidate in discovered] == [
        tmp_path / relative_path for relative_path in expected_relative_posix_paths
    ]


@pytest.mark.parametrize(
    ("relative_paths", "expected_relative_posix_paths"),
    [
        pytest.param(
            ["notes.txt", "IMG_0001.JPG", "archive.zip", "README", "IMG_0002.PNG"],
            ["IMG_0001.JPG", "IMG_0002.PNG"],
            id="ignores-non-image-files-and-extensionless-files",
        ),
        pytest.param(
            ["IMG_0001.JPG.bak", "IMG_0002.", ".jpg", "IMG_0003.JPG"],
            ["IMG_0003.JPG"],
            id="ignores-trailing-suffix-lookalikes",
        ),
    ],
)
def test_discover_candidate_files_ignores_non_matching_files(
    tmp_path: pathlib.Path,
    relative_paths: list[str],
    expected_relative_posix_paths: list[str],
) -> None:
    for relative_path in relative_paths:
        (tmp_path / relative_path).write_bytes(b"")

    discovered = discover_candidate_files(tmp_path)

    assert [candidate.relative_posix_path for candidate in discovered] == (
        expected_relative_posix_paths
    )


def test_discover_candidate_files_ignores_directories_named_like_images(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "holiday.jpg").mkdir()
    (tmp_path / "IMG_0001.JPG").write_bytes(b"")

    discovered = discover_candidate_files(tmp_path)

    assert [candidate.relative_posix_path for candidate in discovered] == ["IMG_0001.JPG"]


@pytest.mark.parametrize(
    ("recursive", "relative_paths", "expected_relative_posix_paths"),
    [
        pytest.param(
            True,
            [
                "IMG_0001.JPG",
                "100CAM/IMG_0002.JPG",
                "100CAM/101CAM/IMG_0003.JPG",
            ],
            [
                "100CAM/101CAM/IMG_0003.JPG",
                "100CAM/IMG_0002.JPG",
                "IMG_0001.JPG",
            ],
            id="recursive-default-includes-nested-files",
        ),
        pytest.param(
            False,
            [
                "IMG_0001.JPG",
                "100CAM/IMG_0002.JPG",
                "100CAM/101CAM/IMG_0003.JPG",
            ],
            ["IMG_0001.JPG"],
            id="top-level-only-excludes-nested-files",
        ),
        pytest.param(
            False,
            ["100CAM/IMG_0001.JPG", "200CAM/IMG_0002.JPG"],
            [],
            id="top-level-only-with-nested-files-exclusively",
        ),
    ],
)
def test_discover_candidate_files_respects_recursion_flag(
    tmp_path: pathlib.Path,
    recursive: bool,
    relative_paths: list[str],
    expected_relative_posix_paths: list[str],
) -> None:
    for relative_path in relative_paths:
        image_path = tmp_path / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(b"")

    discovered = discover_candidate_files(tmp_path, recursive=recursive)

    assert [candidate.relative_posix_path for candidate in discovered] == (
        expected_relative_posix_paths
    )


@pytest.mark.parametrize(
    ("relative_paths", "expected_relative_posix_paths"),
    [
        pytest.param(
            [
                "200CAM/IMG_0001.JPG",
                "100CAM/IMG_0010.JPG",
                "100CAM/IMG_0002.JPG",
                "IMG_0009.JPG",
                "trip/100CAM/IMG_0001.JPG",
            ],
            [
                "100CAM/IMG_0002.JPG",
                "100CAM/IMG_0010.JPG",
                "200CAM/IMG_0001.JPG",
                "IMG_0009.JPG",
                "trip/100CAM/IMG_0001.JPG",
            ],
            id="rolled-over-camera-folders-sorted-by-relative-posix-path",
        ),
        pytest.param(
            ["b/IMG_0001.JPG", "a/IMG_0001.JPG", "a/IMG_0000.JPG", "IMG_0002.JPG"],
            ["IMG_0002.JPG", "a/IMG_0000.JPG", "a/IMG_0001.JPG", "b/IMG_0001.JPG"],
            id="source-order-does-not-affect-result-order",
        ),
    ],
)
def test_discover_candidate_files_orders_by_relative_posix_path(
    tmp_path: pathlib.Path,
    relative_paths: list[str],
    expected_relative_posix_paths: list[str],
) -> None:
    for relative_path in relative_paths:
        image_path = tmp_path / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(b"")

    discovered = discover_candidate_files(tmp_path)

    assert [candidate.relative_posix_path for candidate in discovered] == (
        expected_relative_posix_paths
    )


@pytest.mark.parametrize(
    "recursive", [pytest.param(True, id="recursive"), pytest.param(False, id="top-level-only")]
)
def test_discover_candidate_files_returns_empty_list_for_empty_directory(
    tmp_path: pathlib.Path,
    recursive: bool,
) -> None:
    discovered = discover_candidate_files(tmp_path, recursive=recursive)

    assert discovered == []


def test_scan_source_images_is_exported_from_discovery_only() -> None:
    assert i2v._discovery.scan_source_images is scan_source_images
    assert not hasattr(i2v._exif, "scan_source_images")


def test_scan_source_images_returns_records_in_candidate_order(
    tmp_path: pathlib.Path,
) -> None:
    candidates = []
    for file_name, timestamp_text in [
        ("200CAM/IMG_0005.JPG", "2024:05:01 09:00:00"),
        ("100CAM/IMG_0001.JPG", "2024:05:01 06:00:00"),
        ("100CAM/IMG_0002.JPG", "2024:05:01 06:05:00"),
    ]:
        image_path = tmp_path / file_name
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
        exif = PIL.Image.Exif()
        exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text}
        image.save(image_path, format="JPEG", exif=exif.tobytes())
        candidates.append(DiscoveredFile(path=image_path, relative_posix_path=file_name))

    result = scan_source_images(candidates)

    assert [record.relative_posix_path for record in result.records] == [
        "200CAM/IMG_0005.JPG",
        "100CAM/IMG_0001.JPG",
        "100CAM/IMG_0002.JPG",
    ]
    assert result.skipped_invalid_count == 0


def test_scan_source_images_fails_fast_on_corrupt_candidate(
    tmp_path: pathlib.Path,
) -> None:
    valid_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    image.save(valid_path, format="JPEG", exif=exif.tobytes())
    corrupt_path = tmp_path / "IMG_0002.JPG"
    corrupt_path.write_bytes(b"not an image at all")
    trailing_path = tmp_path / "IMG_0003.JPG"
    image.save(trailing_path, format="JPEG", exif=exif.tobytes())
    candidates = [
        DiscoveredFile(path=valid_path, relative_posix_path="IMG_0001.JPG"),
        DiscoveredFile(path=corrupt_path, relative_posix_path="IMG_0002.JPG"),
        DiscoveredFile(path=trailing_path, relative_posix_path="IMG_0003.JPG"),
    ]

    with pytest.raises(InvalidImageError) as error_info:
        scan_source_images(candidates)

    assert error_info.value.offending_path == corrupt_path


def test_scan_source_images_fails_fast_on_missing_capture_timestamp(
    tmp_path: pathlib.Path,
) -> None:
    valid_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    image.save(valid_path, format="JPEG", exif=exif.tobytes())
    untimestamped_path = tmp_path / "IMG_0002.JPG"
    image.save(untimestamped_path, format="JPEG")
    candidates = [
        DiscoveredFile(path=valid_path, relative_posix_path="IMG_0001.JPG"),
        DiscoveredFile(path=untimestamped_path, relative_posix_path="IMG_0002.JPG"),
    ]

    with pytest.raises(InvalidImageError) as error_info:
        scan_source_images(candidates)

    assert error_info.value.offending_path == untimestamped_path


def test_scan_source_images_skips_corrupt_candidate_with_debug_and_aggregated_warning(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    image.save(first_path, format="JPEG", exif=exif.tobytes())
    corrupt_path = tmp_path / "IMG_0002.JPG"
    corrupt_path.write_bytes(b"not an image at all")
    last_path = tmp_path / "IMG_0003.JPG"
    image.save(last_path, format="JPEG", exif=exif.tobytes())
    candidates = [
        DiscoveredFile(path=first_path, relative_posix_path="IMG_0001.JPG"),
        DiscoveredFile(path=corrupt_path, relative_posix_path="IMG_0002.JPG"),
        DiscoveredFile(path=last_path, relative_posix_path="IMG_0003.JPG"),
    ]

    with caplog.at_level(logging.DEBUG, logger="i2v._discovery"):
        result = scan_source_images(candidates, skip_invalid=True)

    assert [record.relative_posix_path for record in result.records] == [
        "IMG_0001.JPG",
        "IMG_0003.JPG",
    ]
    assert result.skipped_invalid_count == 1
    assert messages_at_level(caplog, logging.DEBUG) == ["unreadable image header: IMG_0002.JPG"]
    assert messages_at_level(caplog, logging.WARNING) == [
        "Skipped invalid Source Images: 1 (unreadable image header)"
    ]
    assert str(tmp_path) not in caplog.text


def test_scan_source_images_skips_untimestamped_candidate_with_debug_and_aggregated_warning(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    image.save(first_path, format="JPEG", exif=exif.tobytes())
    untimestamped_path = tmp_path / "IMG_0002.JPG"
    image.save(untimestamped_path, format="JPEG")
    last_path = tmp_path / "IMG_0003.JPG"
    image.save(last_path, format="JPEG", exif=exif.tobytes())
    candidates = [
        DiscoveredFile(path=first_path, relative_posix_path="IMG_0001.JPG"),
        DiscoveredFile(path=untimestamped_path, relative_posix_path="IMG_0002.JPG"),
        DiscoveredFile(path=last_path, relative_posix_path="IMG_0003.JPG"),
    ]

    with caplog.at_level(logging.DEBUG, logger="i2v._discovery"):
        result = scan_source_images(candidates, skip_invalid=True)

    assert [record.relative_posix_path for record in result.records] == [
        "IMG_0001.JPG",
        "IMG_0003.JPG",
    ]
    assert result.skipped_invalid_count == 1
    assert messages_at_level(caplog, logging.DEBUG) == [
        "missing EXIF capture timestamp: IMG_0002.JPG"
    ]
    assert messages_at_level(caplog, logging.WARNING) == [
        "Skipped invalid Source Images: 1 (missing EXIF capture timestamp)"
    ]
    assert str(tmp_path) not in caplog.text


def test_scan_source_images_reports_every_skipped_candidate(
    tmp_path: pathlib.Path,
) -> None:
    corrupt_path = tmp_path / "IMG_0001.PNG"
    corrupt_path.write_bytes(b"")
    untimestamped_path = tmp_path / "IMG_0002.PNG"
    PIL.Image.new("RGB", (20, 10), (1, 2, 3)).save(untimestamped_path, format="PNG")
    valid_path = tmp_path / "IMG_0003.PNG"
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    image.save(valid_path, format="PNG", exif=exif.tobytes())
    candidates = [
        DiscoveredFile(path=corrupt_path, relative_posix_path="IMG_0001.PNG"),
        DiscoveredFile(path=untimestamped_path, relative_posix_path="IMG_0002.PNG"),
        DiscoveredFile(path=valid_path, relative_posix_path="IMG_0003.PNG"),
    ]

    result = scan_source_images(candidates, skip_invalid=True)

    assert [record.relative_posix_path for record in result.records] == ["IMG_0003.PNG"]
    assert result.skipped_invalid_count == 2


def test_scan_source_images_skips_unsafe_image_dimensions_with_debug_and_aggregated_warning(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first_path = tmp_path / "IMG_0001.PNG"
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    image.save(first_path, format="PNG", exif=exif.tobytes())
    unsafe_path = tmp_path / "IMG_0002.PNG"
    image.save(unsafe_path, format="PNG", exif=exif.tobytes())
    last_path = tmp_path / "IMG_0003.PNG"
    image.save(last_path, format="PNG", exif=exif.tobytes())

    original_open = PIL.Image.open

    def open_declaring_unsafe_dimensions(image_path: str | pathlib.Path) -> PIL.Image.Image:
        if pathlib.Path(image_path).name == "IMG_0002.PNG":
            raise PIL.Image.DecompressionBombError("pixel count beyond the safety limit")
        return original_open(image_path)

    monkeypatch.setattr(PIL.Image, "open", open_declaring_unsafe_dimensions)
    candidates = [
        DiscoveredFile(path=first_path, relative_posix_path="IMG_0001.PNG"),
        DiscoveredFile(path=unsafe_path, relative_posix_path="IMG_0002.PNG"),
        DiscoveredFile(path=last_path, relative_posix_path="IMG_0003.PNG"),
    ]

    with caplog.at_level(logging.DEBUG, logger="i2v._discovery"):
        result = scan_source_images(candidates, skip_invalid=True)

    assert [record.relative_posix_path for record in result.records] == [
        "IMG_0001.PNG",
        "IMG_0003.PNG",
    ]
    assert result.skipped_invalid_count == 1
    assert messages_at_level(caplog, logging.DEBUG) == ["unsafe image dimensions: IMG_0002.PNG"]
    assert messages_at_level(caplog, logging.WARNING) == [
        "Skipped invalid Source Images: 1 (unsafe image dimensions)"
    ]
    assert str(tmp_path) not in caplog.text


def test_scan_source_images_emits_one_warning_per_skip_reason_with_counts(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    timestamped_exif = PIL.Image.Exif()
    timestamped_exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    timestamped_exif_bytes = timestamped_exif.tobytes()
    corrupt_paths = ["IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG"]
    untimestamped_paths = ["IMG_0004.JPG", "IMG_0005.JPG"]
    valid_paths = ["IMG_0006.JPG", "IMG_0007.JPG"]
    for corrupt_path in corrupt_paths:
        (tmp_path / corrupt_path).write_bytes(b"not an image at all")
    for untimestamped_path in untimestamped_paths:
        image.save(tmp_path / untimestamped_path, format="JPEG")
    for valid_path in valid_paths:
        image.save(tmp_path / valid_path, format="JPEG", exif=timestamped_exif_bytes)
    candidates = [
        DiscoveredFile(path=tmp_path / candidate_path, relative_posix_path=candidate_path)
        for candidate_path in corrupt_paths + untimestamped_paths + valid_paths
    ]

    with caplog.at_level(logging.DEBUG, logger="i2v._discovery"):
        result = scan_source_images(candidates, skip_invalid=True)

    assert [record.relative_posix_path for record in result.records] == [
        "IMG_0006.JPG",
        "IMG_0007.JPG",
    ]
    assert result.skipped_invalid_count == 5
    assert messages_at_level(caplog, logging.DEBUG) == [
        "unreadable image header: IMG_0001.JPG",
        "unreadable image header: IMG_0002.JPG",
        "unreadable image header: IMG_0003.JPG",
        "missing EXIF capture timestamp: IMG_0004.JPG",
        "missing EXIF capture timestamp: IMG_0005.JPG",
    ]
    assert messages_at_level(caplog, logging.WARNING) == [
        "Skipped invalid Source Images: 3 (unreadable image header)",
        "Skipped invalid Source Images: 2 (missing EXIF capture timestamp)",
    ]
    assert str(tmp_path) not in caplog.text


def test_scan_source_images_advances_scan_hook_once_per_candidate(
    tmp_path: pathlib.Path,
) -> None:
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    exif_bytes = exif.tobytes()
    candidate_paths = ["IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG"]
    for candidate_path in candidate_paths:
        image.save(tmp_path / candidate_path, format="JPEG", exif=exif_bytes)
    candidates = [
        DiscoveredFile(path=tmp_path / candidate_path, relative_posix_path=candidate_path)
        for candidate_path in candidate_paths
    ]
    scanned_count = 0

    def count_scanned_candidate() -> None:
        nonlocal scanned_count
        scanned_count += 1

    result = scan_source_images(candidates, on_candidate_scanned=count_scanned_candidate)

    assert len(result.records) == len(candidates)
    assert scanned_count == len(candidates)


def test_scan_source_images_advances_scan_hook_for_every_skipped_candidate(
    tmp_path: pathlib.Path,
) -> None:
    corrupt_path = tmp_path / "IMG_0001.JPG"
    corrupt_path.write_bytes(b"not an image at all")
    untimestamped_path = tmp_path / "IMG_0002.JPG"
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    image.save(untimestamped_path, format="JPEG")
    valid_path = tmp_path / "IMG_0003.JPG"
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    image.save(valid_path, format="JPEG", exif=exif.tobytes())
    candidates = [
        DiscoveredFile(path=corrupt_path, relative_posix_path="IMG_0001.JPG"),
        DiscoveredFile(path=untimestamped_path, relative_posix_path="IMG_0002.JPG"),
        DiscoveredFile(path=valid_path, relative_posix_path="IMG_0003.JPG"),
    ]
    scanned_count = 0

    def count_scanned_candidate() -> None:
        nonlocal scanned_count
        scanned_count += 1

    result = scan_source_images(
        candidates,
        skip_invalid=True,
        on_candidate_scanned=count_scanned_candidate,
    )

    assert [record.relative_posix_path for record in result.records] == ["IMG_0003.JPG"]
    assert result.skipped_invalid_count == 2
    assert scanned_count == len(candidates)


def test_scan_source_images_leaves_scan_hook_at_completed_candidates_on_fail_fast(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    valid_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:00:00"}
    image.save(valid_path, format="JPEG", exif=exif.tobytes())
    corrupt_path = tmp_path / "IMG_0002.JPG"
    corrupt_path.write_bytes(b"not an image at all")
    trailing_path = tmp_path / "IMG_0003.JPG"
    image.save(trailing_path, format="JPEG", exif=exif.tobytes())
    candidates = [
        DiscoveredFile(path=valid_path, relative_posix_path="IMG_0001.JPG"),
        DiscoveredFile(path=corrupt_path, relative_posix_path="IMG_0002.JPG"),
        DiscoveredFile(path=trailing_path, relative_posix_path="IMG_0003.JPG"),
    ]
    scanned_count = 0

    def count_scanned_candidate() -> None:
        nonlocal scanned_count
        scanned_count += 1

    with (
        caplog.at_level(logging.DEBUG, logger="i2v._discovery"),
        pytest.raises(InvalidImageError) as error_info,
    ):
        scan_source_images(candidates, on_candidate_scanned=count_scanned_candidate)

    assert error_info.value.offending_path == corrupt_path
    assert str(corrupt_path) in str(error_info.value)
    assert scanned_count == 1
    assert messages_at_level(caplog, logging.DEBUG) == []
    assert messages_at_level(caplog, logging.WARNING) == []
