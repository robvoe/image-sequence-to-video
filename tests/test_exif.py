"""Verify header-only EXIF extraction, tag sanitization, and invalid-file scanning."""

import datetime
import pathlib

import PIL.ExifTags
import PIL.Image
import PIL.TiffImagePlugin
import pytest

import i2v._exif
from i2v._errors import InvalidImageError
from i2v._exif import read_source_image_record
from i2v._models import DiscoveredFile, ExifExposureTags, FrameDimensions


@pytest.mark.parametrize(
    (
        "file_name",
        "image_format",
        "exif_tags",
        "expected_capture_local_time",
        "expected_capture_offset",
        "expected_exposure_tags",
    ),
    [
        pytest.param(
            "IMG_0001.JPG",
            "JPEG",
            {
                0x9003: "2024:05:01 06:07:08",
                0x9291: "123456",
                0x9011: "+02:00",
                0x829A: 0.008,
                0x829D: 2.8,
                0x8827: 400,
            },
            datetime.datetime(2024, 5, 1, 6, 7, 8, 123456),
            datetime.timedelta(hours=2),
            ExifExposureTags(exposure_time_seconds=0.008, f_number=2.8, iso_speed=400.0),
            id="jpeg-exif-sub-ifd",
        ),
        pytest.param(
            "IMG_0002.PNG",
            "PNG",
            {
                0x9003: "2024:05:01 06:07:08",
                0x9291: "123456",
                0x9011: "+02:00",
                0x829A: 0.008,
                0x829D: 2.8,
                0x8827: 400,
            },
            datetime.datetime(2024, 5, 1, 6, 7, 8, 123456),
            datetime.timedelta(hours=2),
            ExifExposureTags(exposure_time_seconds=0.008, f_number=2.8, iso_speed=400.0),
            id="png-exif-sub-ifd",
        ),
        pytest.param(
            "IMG_0003.WEBP",
            "WEBP",
            {
                0x9003: "2024:05:01 06:07:08",
                0x9291: "123456",
                0x9011: "+02:00",
                0x829A: 0.008,
                0x829D: 2.8,
                0x8827: 400,
            },
            datetime.datetime(2024, 5, 1, 6, 7, 8, 123456),
            datetime.timedelta(hours=2),
            ExifExposureTags(exposure_time_seconds=0.008, f_number=2.8, iso_speed=400.0),
            id="webp-exif-sub-ifd",
        ),
        pytest.param(
            "IMG_0004.TIF",
            "TIFF",
            {
                0x9003: "2024:05:01 06:07:08",
                0x9291: "123456",
                0x9011: "+02:00",
                0x829A: 0.008,
                0x829D: 2.8,
                0x8827: 400,
            },
            datetime.datetime(2024, 5, 1, 6, 7, 8, 123456),
            datetime.timedelta(hours=2),
            ExifExposureTags(exposure_time_seconds=0.008, f_number=2.8, iso_speed=400.0),
            id="tiff-exif-sub-ifd",
        ),
    ],
)
def test_read_source_image_record_extracts_exif_sub_ifd_tags(
    tmp_path: pathlib.Path,
    file_name: str,
    image_format: str,
    exif_tags: dict[int, object],
    expected_capture_local_time: datetime.datetime,
    expected_capture_offset: datetime.timedelta,
    expected_exposure_tags: ExifExposureTags,
) -> None:
    image_path = tmp_path / file_name
    image = PIL.Image.new("RGB", (40, 30), (11, 22, 33))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = exif_tags
    image.save(image_path, format=image_format, exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path=file_name)
    )

    assert record.path == image_path
    assert record.relative_posix_path == file_name
    assert record.capture_local_time == expected_capture_local_time
    assert record.capture_offset == expected_capture_offset
    assert record.oriented_dimensions == FrameDimensions(width=40, height=30)
    assert record.exposure_tags == expected_exposure_tags


@pytest.mark.parametrize(
    ("file_name", "image_format"),
    [
        pytest.param("IMG_0001.JPG", "JPEG", id="jpeg-root-ifd0"),
        pytest.param("IMG_0002.PNG", "PNG", id="png-root-ifd0"),
        pytest.param("IMG_0003.TIF", "TIFF", id="tiff-root-ifd0"),
    ],
)
def test_read_source_image_record_falls_back_to_root_exif_tags(
    tmp_path: pathlib.Path,
    file_name: str,
    image_format: str,
) -> None:
    image_path = tmp_path / file_name
    image = PIL.Image.new("RGB", (24, 16), (5, 6, 7))
    exif = PIL.Image.Exif()
    exif[0x9003] = "2024:05:01 06:07:08"
    exif[0x829A] = 0.5
    exif[0x8827] = 200
    image.save(image_path, format=image_format, exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path=file_name)
    )

    assert record.capture_local_time == datetime.datetime(2024, 5, 1, 6, 7, 8)
    assert record.exposure_tags == ExifExposureTags(
        exposure_time_seconds=0.5,
        f_number=None,
        iso_speed=200.0,
    )


@pytest.mark.parametrize(
    ("subsecond_text", "expected_microsecond"),
    [
        pytest.param("1", 100000, id="single-digit-is-tenths-of-a-second"),
        pytest.param("12", 120000, id="two-digits-are-centiseconds"),
        pytest.param("123", 123000, id="three-digits-are-milliseconds"),
        pytest.param("123456", 123456, id="six-digits-are-microseconds"),
        pytest.param("123456789", 123456, id="finer-than-microsecond-precision-is-truncated"),
        pytest.param("123\x00\x00", 123000, id="nul-padding-is-stripped"),
        pytest.param(" 12 ", 120000, id="whitespace-padding-is-stripped"),
    ],
)
def test_read_source_image_record_right_pads_subsecond_original(
    tmp_path: pathlib.Path,
    subsecond_text: str,
    expected_microsecond: int,
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 20), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {
        0x9003: "2024:05:01 06:07:08",
        0x9291: subsecond_text,
    }
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
    )

    assert record.capture_local_time == datetime.datetime(2024, 5, 1, 6, 7, 8, expected_microsecond)


@pytest.mark.parametrize(
    ("timestamp_tag", "subsecond_tag", "subsecond_text"),
    [
        pytest.param(0x9003, 0x9291, "\u00b2", id="original-superscript-two"),
        pytest.param(
            0x9003,
            0x9291,
            "\u0661\u0662\u0663",
            id="original-arabic-indic-digits",
        ),
        pytest.param(
            0x9003,
            0x9291,
            "\uff11\uff12\uff13",
            id="original-fullwidth-digits",
        ),
        pytest.param(0x9004, 0x9292, "\u00b2", id="digitized-superscript-two"),
        pytest.param(
            0x9004,
            0x9292,
            "\u0661\u0662\u0663",
            id="digitized-arabic-indic-digits",
        ),
        pytest.param(
            0x9004,
            0x9292,
            "\uff11\uff12\uff13",
            id="digitized-fullwidth-digits",
        ),
    ],
)
def test_read_source_image_record_ignores_non_ascii_subsecond_digits(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    timestamp_tag: int,
    subsecond_tag: int,
    subsecond_text: str,
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 20), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {timestamp_tag: "2024:05:01 06:07:08"}
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    original_lookup_exif_tag = i2v._exif._lookup_exif_tag

    def lookup_with_non_ascii_subsecond(read_exif: PIL.Image.Exif, tag: int) -> object:
        if tag == subsecond_tag:
            return subsecond_text
        return original_lookup_exif_tag(read_exif, tag)

    # Pillow rewrites non-ASCII tag text to `?` on save, so the raw header text a
    # third-party writer can leave behind is supplied through the tag lookup.
    monkeypatch.setattr(i2v._exif, "_lookup_exif_tag", lookup_with_non_ascii_subsecond)

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
    )

    assert record.capture_local_time == datetime.datetime(2024, 5, 1, 6, 7, 8)


@pytest.mark.parametrize(
    ("timestamp_text", "offset_text", "expected_capture_local_time", "expected_offset"),
    [
        pytest.param(
            "2024:05:01 06:07:08",
            " +02:00 \x00",
            datetime.datetime(2024, 5, 1, 6, 7, 8),
            datetime.timedelta(hours=2),
            id="nul-and-whitespace-padded-offset",
        ),
        pytest.param(
            "\x002024:05:01 06:07:08\x00\x00",
            "+00:00",
            datetime.datetime(2024, 5, 1, 6, 7, 8),
            datetime.timedelta(0),
            id="nul-padded-timestamp-with-zero-offset",
        ),
    ],
)
def test_read_source_image_record_strips_tag_padding(
    tmp_path: pathlib.Path,
    timestamp_text: str,
    offset_text: str,
    expected_capture_local_time: datetime.datetime,
    expected_offset: datetime.timedelta,
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 20), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: timestamp_text, 0x9011: offset_text}
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
    )

    assert record.capture_local_time == expected_capture_local_time
    assert record.capture_offset == expected_offset


@pytest.mark.parametrize(
    ("exif_tags", "expected_capture_local_time", "expected_offset"),
    [
        pytest.param(
            {
                0x9004: "2024:06:02 07:08:09",
                0x9292: "25",
                0x9012: "-05:00",
            },
            datetime.datetime(2024, 6, 2, 7, 8, 9, 250000),
            datetime.timedelta(hours=-5),
            id="digitized-timestamp-with-digitized-subsecond-and-offset",
        ),
        pytest.param(
            {0x9004: "2024:06:02 07:08:09"},
            datetime.datetime(2024, 6, 2, 7, 8, 9),
            None,
            id="digitized-timestamp-without-subsecond-or-offset",
        ),
    ],
)
def test_read_source_image_record_falls_back_to_digitized_timestamp(
    tmp_path: pathlib.Path,
    exif_tags: dict[int, object],
    expected_capture_local_time: datetime.datetime,
    expected_offset: datetime.timedelta | None,
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 20), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = exif_tags
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
    )

    assert record.capture_local_time == expected_capture_local_time
    assert record.capture_offset == expected_offset


@pytest.mark.parametrize(
    ("exif_tags", "expected_microsecond", "expected_offset", "expected_instant_utc"),
    [
        pytest.param(
            {
                0x9003: "2024:05:01 06:07:08",
                0x9292: "123456",
                0x9012: "+02:00",
            },
            0,
            None,
            None,
            id="digitized-subsecond-and-offset-ignored-for-original-timestamp",
        ),
        pytest.param(
            {
                0x9004: "2024:05:01 06:07:08",
                0x9291: "123456",
                0x9011: "+02:00",
            },
            0,
            None,
            None,
            id="original-subsecond-and-offset-ignored-for-digitized-timestamp",
        ),
        pytest.param(
            {
                0x9003: "2024:05:01 06:07:08",
                0x9291: "5",
                0x9011: "+02:00",
                0x9292: "123456",
                0x9012: "-05:00",
            },
            500000,
            datetime.timedelta(hours=2),
            datetime.datetime(2024, 5, 1, 4, 7, 8, 500000, tzinfo=datetime.UTC),
            id="original-tags-win-over-present-digitized-tags",
        ),
    ],
)
def test_read_source_image_record_never_cross_pairs_original_and_digitized_tags(
    tmp_path: pathlib.Path,
    exif_tags: dict[int, object],
    expected_microsecond: int,
    expected_offset: datetime.timedelta | None,
    expected_instant_utc: datetime.datetime | None,
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 20), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = exif_tags
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
    )

    assert record.capture_local_time.microsecond == expected_microsecond
    assert record.capture_offset == expected_offset
    assert record.capture_instant_utc == expected_instant_utc


@pytest.mark.parametrize(
    ("offset_text", "expected_offset", "expected_instant_utc"),
    [
        pytest.param(
            "+02:00",
            datetime.timedelta(hours=2),
            datetime.datetime(2024, 5, 1, 4, 7, 8, tzinfo=datetime.UTC),
            id="positive-offset",
        ),
        pytest.param(
            "-05:00",
            datetime.timedelta(hours=-5),
            datetime.datetime(2024, 5, 1, 11, 7, 8, tzinfo=datetime.UTC),
            id="negative-offset",
        ),
        pytest.param(
            "+00:00",
            datetime.timedelta(0),
            datetime.datetime(2024, 5, 1, 6, 7, 8, tzinfo=datetime.UTC),
            id="explicit-zero-offset",
        ),
        pytest.param(
            "-00:30",
            datetime.timedelta(minutes=-30),
            datetime.datetime(2024, 5, 1, 6, 37, 8, tzinfo=datetime.UTC),
            id="half-hour-offset",
        ),
        pytest.param(
            "+23:59",
            datetime.timedelta(hours=23, minutes=59),
            datetime.datetime(2024, 4, 30, 6, 8, 8, tzinfo=datetime.UTC),
            id="largest-well-formed-offset",
        ),
        pytest.param("+25:00", None, None, id="hour-out-of-range"),
        pytest.param("+24:00", None, None, id="hour-just-out-of-range"),
        pytest.param("+02:60", None, None, id="minute-out-of-range"),
        pytest.param("12:00", None, None, id="missing-sign"),
        pytest.param("+02", None, None, id="missing-minutes"),
        pytest.param("", None, None, id="blank"),
        pytest.param("garbage", None, None, id="malformed"),
    ],
)
def test_read_source_image_record_parses_well_formed_offsets_only(
    tmp_path: pathlib.Path,
    offset_text: str,
    expected_offset: datetime.timedelta | None,
    expected_instant_utc: datetime.datetime | None,
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 20), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {
        0x9003: "2024:05:01 06:07:08",
        0x9011: offset_text,
    }
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
    )

    assert record.capture_offset == expected_offset
    assert record.capture_instant_utc == expected_instant_utc


@pytest.mark.parametrize(
    ("stored_orientation", "expected_dimensions"),
    [
        pytest.param(1, FrameDimensions(width=40, height=30), id="orientation-1"),
        pytest.param(2, FrameDimensions(width=40, height=30), id="orientation-2"),
        pytest.param(3, FrameDimensions(width=40, height=30), id="orientation-3"),
        pytest.param(4, FrameDimensions(width=40, height=30), id="orientation-4"),
        pytest.param(5, FrameDimensions(width=30, height=40), id="orientation-5"),
        pytest.param(6, FrameDimensions(width=30, height=40), id="orientation-6"),
        pytest.param(7, FrameDimensions(width=30, height=40), id="orientation-7"),
        pytest.param(8, FrameDimensions(width=30, height=40), id="orientation-8"),
        pytest.param(None, FrameDimensions(width=40, height=30), id="orientation-absent"),
        pytest.param(0, FrameDimensions(width=40, height=30), id="orientation-zero-invalid"),
        pytest.param(9, FrameDimensions(width=40, height=30), id="orientation-nine-invalid"),
    ],
)
def test_read_source_image_record_applies_orientation_to_dimensions(
    tmp_path: pathlib.Path,
    stored_orientation: int | None,
    expected_dimensions: FrameDimensions,
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (40, 30), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:07:08"}
    if stored_orientation is not None:
        exif[0x0112] = stored_orientation
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
    )

    assert record.oriented_dimensions == expected_dimensions


@pytest.mark.parametrize(
    (
        "file_name",
        "image_format",
        "stored_orientation",
        "expected_dimensions",
        "expected_aspect_ratio",
    ),
    [
        pytest.param(
            "IMG_0001.JPG",
            "JPEG",
            6,
            FrameDimensions(width=30, height=40),
            0.75,
            id="rotated-jpeg-orientation-6",
        ),
        pytest.param(
            "IMG_0002.PNG",
            "PNG",
            6,
            FrameDimensions(width=30, height=40),
            0.75,
            id="rotated-png-orientation-6",
        ),
        pytest.param(
            "IMG_0003.WEBP",
            "WEBP",
            6,
            FrameDimensions(width=30, height=40),
            0.75,
            id="rotated-webp-orientation-6",
        ),
        pytest.param(
            "IMG_0004.TIF",
            "TIFF",
            6,
            FrameDimensions(width=30, height=40),
            0.75,
            id="rotated-tiff-orientation-6",
        ),
        pytest.param(
            "IMG_0005.JPG",
            "JPEG",
            8,
            FrameDimensions(width=30, height=40),
            0.75,
            id="rotated-jpeg-orientation-8",
        ),
        pytest.param(
            "IMG_0006.PNG",
            "PNG",
            8,
            FrameDimensions(width=30, height=40),
            0.75,
            id="rotated-png-orientation-8",
        ),
        pytest.param(
            "IMG_0007.WEBP",
            "WEBP",
            8,
            FrameDimensions(width=30, height=40),
            0.75,
            id="rotated-webp-orientation-8",
        ),
        pytest.param(
            "IMG_0008.TIF",
            "TIFF",
            8,
            FrameDimensions(width=30, height=40),
            0.75,
            id="rotated-tiff-orientation-8",
        ),
        pytest.param(
            "IMG_0009.TIF",
            "TIFF",
            1,
            FrameDimensions(width=40, height=30),
            40 / 30,
            id="unrotated-tiff-orientation-1",
        ),
        pytest.param(
            "IMG_0010.TIF",
            "TIFF",
            None,
            FrameDimensions(width=40, height=30),
            40 / 30,
            id="unrotated-tiff-without-orientation",
        ),
    ],
)
def test_read_source_image_record_reports_true_dimensions_once_per_format(
    tmp_path: pathlib.Path,
    file_name: str,
    image_format: str,
    stored_orientation: int | None,
    expected_dimensions: FrameDimensions,
    expected_aspect_ratio: float,
) -> None:
    image_path = tmp_path / file_name
    image = PIL.Image.new("RGB", (40, 30), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:07:08"}
    if stored_orientation is not None:
        exif[0x0112] = stored_orientation
    image.save(image_path, format=image_format, exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path=file_name)
    )

    assert record.oriented_dimensions == expected_dimensions
    assert record.oriented_dimensions.aspect_ratio == expected_aspect_ratio


@pytest.mark.parametrize(
    ("exif_tags", "expected_exposure_tags"),
    [
        pytest.param(
            {0x829A: 0.008, 0x829D: 2.8, 0x8827: 400},
            ExifExposureTags(exposure_time_seconds=0.008, f_number=2.8, iso_speed=400.0),
            id="complete-valid-tags",
        ),
        pytest.param(
            {0x829A: 0.008, 0x829D: 2.8, 0x8827: 400, 0x9204: 2.0},
            ExifExposureTags(exposure_time_seconds=0.008, f_number=2.8, iso_speed=400.0),
            id="exposure-bias-value-is-ignored",
        ),
        pytest.param(
            {0x829A: PIL.TiffImagePlugin.IFDRational(0, 0), 0x829D: 2.8, 0x8827: 400},
            ExifExposureTags(exposure_time_seconds=None, f_number=2.8, iso_speed=400.0),
            id="zero-denominator-rational-becomes-none",
        ),
        pytest.param(
            {0x829A: float("nan"), 0x829D: 2.8},
            ExifExposureTags(exposure_time_seconds=None, f_number=2.8, iso_speed=None),
            id="nan-becomes-none",
        ),
        pytest.param(
            {0x829A: 0.008, 0x829D: float("inf")},
            ExifExposureTags(exposure_time_seconds=0.008, f_number=None, iso_speed=None),
            id="infinity-becomes-none",
        ),
        pytest.param(
            {0x829A: -0.5, 0x829D: 0.0},
            ExifExposureTags(exposure_time_seconds=None, f_number=None, iso_speed=None),
            id="non-positive-values-become-none",
        ),
        pytest.param(
            {0x8827: (400,)},
            ExifExposureTags(exposure_time_seconds=None, f_number=None, iso_speed=400.0),
            id="iso-single-element-tuple",
        ),
        pytest.param(
            {0x8827: (400, 800)},
            ExifExposureTags(exposure_time_seconds=None, f_number=None, iso_speed=400.0),
            id="iso-tuple-takes-first-positive-element",
        ),
        pytest.param(
            {0x8827: (0, 800)},
            ExifExposureTags(exposure_time_seconds=None, f_number=None, iso_speed=800.0),
            id="iso-tuple-skips-zero-element",
        ),
        pytest.param(
            {0x8827: (0, 0)},
            ExifExposureTags(exposure_time_seconds=None, f_number=None, iso_speed=None),
            id="iso-tuple-without-positive-element-becomes-none",
        ),
        pytest.param(
            {0x8827: 0},
            ExifExposureTags(exposure_time_seconds=None, f_number=None, iso_speed=None),
            id="zero-iso-becomes-none",
        ),
        pytest.param(
            {0x8827: -400},
            ExifExposureTags(exposure_time_seconds=None, f_number=None, iso_speed=None),
            id="negative-iso-becomes-none",
        ),
        pytest.param(
            {0x8827: PIL.TiffImagePlugin.IFDRational(400, 1)},
            ExifExposureTags(exposure_time_seconds=None, f_number=None, iso_speed=400.0),
            id="rational-iso-is-accepted",
        ),
        pytest.param(
            {},
            ExifExposureTags(exposure_time_seconds=None, f_number=None, iso_speed=None),
            id="absent-exposure-tags",
        ),
    ],
)
def test_read_source_image_record_sanitizes_exposure_tags(
    tmp_path: pathlib.Path,
    exif_tags: dict[int, object],
    expected_exposure_tags: ExifExposureTags,
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 20), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif_tags_with_timestamp: dict[int, object] = {0x9003: "2024:05:01 06:07:08"}
    exif_tags_with_timestamp.update(exif_tags)
    exif[PIL.ExifTags.IFD.Exif] = exif_tags_with_timestamp
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
    )

    assert record.exposure_tags == expected_exposure_tags


@pytest.mark.parametrize(
    "exif_tags",
    [
        pytest.param({}, id="no-exif-tags"),
        pytest.param({0x0132: "2024:05:01 06:07:08"}, id="root-date-time-only"),
        pytest.param({0x9204: 2.0}, id="exposure-bias-only"),
        pytest.param({0x9003: "2024-05-01 06:07:08"}, id="iso-8601-shaped-timestamp"),
        pytest.param({0x9003: "garbage"}, id="unparseable-timestamp"),
        pytest.param({0x9003: ""}, id="blank-timestamp"),
        pytest.param({0x9003: "2024:13:01 06:07:08"}, id="month-out-of-range"),
        pytest.param({0x9004: "2024:05:01"}, id="digitized-date-without-time"),
    ],
)
def test_read_source_image_record_rejects_missing_capture_timestamp(
    tmp_path: pathlib.Path,
    exif_tags: dict[int, object],
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 20), (1, 2, 3))
    exif = PIL.Image.Exif()
    for tag, value in exif_tags.items():
        exif[tag] = value
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    with pytest.raises(InvalidImageError) as error_info:
        read_source_image_record(
            DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
        )

    assert error_info.value.offending_path == image_path
    assert str(image_path) in str(error_info.value)
    assert "missing EXIF capture timestamp" in str(error_info.value)


@pytest.mark.parametrize(
    ("file_name", "raw_bytes"),
    [
        pytest.param("corrupt.jpg", b"not an image at all", id="text-payload"),
        pytest.param("empty.png", b"", id="empty-file"),
        pytest.param("truncated.jpg", b"\xff\xd8\xff", id="truncated-jpeg-header"),
        pytest.param("truncated.tif", b"II*\x00", id="truncated-tiff-header"),
        pytest.param("truncated.png", b"\x89PNG\r\n\x1a\n", id="truncated-png-header"),
    ],
)
def test_read_source_image_record_rejects_unreadable_image_header(
    tmp_path: pathlib.Path,
    file_name: str,
    raw_bytes: bytes,
) -> None:
    image_path = tmp_path / file_name
    image_path.write_bytes(raw_bytes)

    with pytest.raises(InvalidImageError) as error_info:
        read_source_image_record(DiscoveredFile(path=image_path, relative_posix_path=file_name))

    assert error_info.value.offending_path == image_path
    assert str(image_path) in str(error_info.value)
    assert "unreadable image header" in str(error_info.value)


def test_read_source_image_record_rejects_unsafe_image_dimensions(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image_path = tmp_path / "IMG_0001.JPG"
    image = PIL.Image.new("RGB", (20, 10), (1, 2, 3))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:07:08"}
    image.save(image_path, format="JPEG", exif=exif.tobytes())

    def open_declaring_unsafe_dimensions(_image_path: pathlib.Path) -> PIL.Image.Image:
        raise PIL.Image.DecompressionBombError("pixel count beyond the safety limit")

    monkeypatch.setattr(PIL.Image, "open", open_declaring_unsafe_dimensions)

    with pytest.raises(InvalidImageError) as error_info:
        read_source_image_record(
            DiscoveredFile(path=image_path, relative_posix_path="IMG_0001.JPG")
        )

    assert error_info.value.offending_path == image_path
    assert str(error_info.value) == f"unsafe image dimensions: {image_path}"


@pytest.mark.parametrize(
    ("file_name", "image_format"),
    [
        pytest.param("IMG_0001.JPG", "JPEG", id="jpeg-header-only"),
        pytest.param("IMG_0002.PNG", "PNG", id="png-header-only"),
        pytest.param("IMG_0003.WEBP", "WEBP", id="webp-header-only"),
        pytest.param("IMG_0004.TIF", "TIFF", id="tiff-header-only"),
    ],
)
def test_read_source_image_record_reads_headers_without_decoding_pixels(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    file_name: str,
    image_format: str,
) -> None:
    image_path = tmp_path / file_name
    image = PIL.Image.new("RGB", (2000, 1500), (11, 22, 33))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:07:08"}
    image.save(image_path, format=image_format, exif=exif.tobytes())

    def fail_on_pixel_decode(_image: PIL.Image.Image) -> None:
        raise AssertionError("reader triggered a full pixel decode")

    monkeypatch.setattr(PIL.Image.Image, "load", fail_on_pixel_decode)

    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path=file_name)
    )

    assert record.oriented_dimensions == FrameDimensions(width=2000, height=1500)
    assert record.capture_local_time == datetime.datetime(2024, 5, 1, 6, 7, 8)
