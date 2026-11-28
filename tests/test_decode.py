"""Verify Source Image decoding, EXIF orientation, sRGB conversion, and diagnostics."""

import os
import pathlib
import struct
import typing

import PIL.ExifTags
import PIL.Image
import PIL.ImageFile
import pytest

from i2v import _decode
from i2v._decode import decode_and_orient_image
from i2v._errors import InvalidImageError
from i2v._exif import read_source_image_record
from i2v._models import DiscoveredFile, FrameDimensions


@pytest.mark.parametrize(
    ("file_name", "image_format", "image_size", "fill_color"),
    [
        pytest.param("frame.jpg", "JPEG", (40, 30), (128, 128, 128), id="jpeg"),
        pytest.param("frame.png", "PNG", (40, 30), (128, 128, 128), id="png"),
        pytest.param("frame.tif", "TIFF", (40, 30), (128, 128, 128), id="tiff"),
        pytest.param("frame.webp", "WEBP", (40, 30), (128, 128, 128), id="webp"),
    ],
)
def test_decode_and_orient_image_returns_opaque_srgb_pixels(
    tmp_path: pathlib.Path,
    file_name: str,
    image_format: str,
    image_size: tuple[int, int],
    fill_color: tuple[int, int, int],
) -> None:
    image_path = tmp_path / file_name
    PIL.Image.new("RGB", image_size, fill_color).save(image_path, format=image_format)

    decoded_image = decode_and_orient_image(image_path)

    assert decoded_image.size == image_size
    assert decoded_image.mode == "RGB"
    assert decoded_image.getbands() == ("R", "G", "B")
    assert decoded_image.getpixel((image_size[0] // 2, image_size[1] // 2)) == fill_color


@pytest.mark.parametrize(
    ("file_name", "image_format", "orientation", "expected_width", "expected_height"),
    [
        pytest.param("o1.jpg", "JPEG", 1, 40, 30, id="jpeg-orientation-1"),
        pytest.param("o2.jpg", "JPEG", 2, 40, 30, id="jpeg-orientation-2"),
        pytest.param("o3.jpg", "JPEG", 3, 40, 30, id="jpeg-orientation-3"),
        pytest.param("o4.jpg", "JPEG", 4, 40, 30, id="jpeg-orientation-4"),
        pytest.param("o5.jpg", "JPEG", 5, 30, 40, id="jpeg-orientation-5"),
        pytest.param("o6.jpg", "JPEG", 6, 30, 40, id="jpeg-orientation-6"),
        pytest.param("o7.jpg", "JPEG", 7, 30, 40, id="jpeg-orientation-7"),
        pytest.param("o8.jpg", "JPEG", 8, 30, 40, id="jpeg-orientation-8"),
        pytest.param("o1.png", "PNG", 1, 40, 30, id="png-orientation-1"),
        pytest.param("o2.png", "PNG", 2, 40, 30, id="png-orientation-2"),
        pytest.param("o3.png", "PNG", 3, 40, 30, id="png-orientation-3"),
        pytest.param("o4.png", "PNG", 4, 40, 30, id="png-orientation-4"),
        pytest.param("o5.png", "PNG", 5, 30, 40, id="png-orientation-5"),
        pytest.param("o6.png", "PNG", 6, 30, 40, id="png-orientation-6"),
        pytest.param("o7.png", "PNG", 7, 30, 40, id="png-orientation-7"),
        pytest.param("o8.png", "PNG", 8, 30, 40, id="png-orientation-8"),
        pytest.param("o1.tif", "TIFF", 1, 40, 30, id="tiff-orientation-1"),
        pytest.param("o2.tif", "TIFF", 2, 40, 30, id="tiff-orientation-2"),
        pytest.param("o3.tif", "TIFF", 3, 40, 30, id="tiff-orientation-3"),
        pytest.param("o4.tif", "TIFF", 4, 40, 30, id="tiff-orientation-4"),
        pytest.param("o5.tif", "TIFF", 5, 30, 40, id="tiff-orientation-5"),
        pytest.param("o6.tif", "TIFF", 6, 30, 40, id="tiff-orientation-6"),
        pytest.param("o7.tif", "TIFF", 7, 30, 40, id="tiff-orientation-7"),
        pytest.param("o8.tif", "TIFF", 8, 30, 40, id="tiff-orientation-8"),
        pytest.param("o1.webp", "WEBP", 1, 40, 30, id="webp-orientation-1"),
        pytest.param("o2.webp", "WEBP", 2, 40, 30, id="webp-orientation-2"),
        pytest.param("o3.webp", "WEBP", 3, 40, 30, id="webp-orientation-3"),
        pytest.param("o4.webp", "WEBP", 4, 40, 30, id="webp-orientation-4"),
        pytest.param("o5.webp", "WEBP", 5, 30, 40, id="webp-orientation-5"),
        pytest.param("o6.webp", "WEBP", 6, 30, 40, id="webp-orientation-6"),
        pytest.param("o7.webp", "WEBP", 7, 30, 40, id="webp-orientation-7"),
        pytest.param("o8.webp", "WEBP", 8, 30, 40, id="webp-orientation-8"),
    ],
)
def test_decode_and_orient_image_applies_exif_orientation(
    tmp_path: pathlib.Path,
    file_name: str,
    image_format: str,
    orientation: int,
    expected_width: int,
    expected_height: int,
) -> None:
    image_path = tmp_path / file_name
    source_image = PIL.Image.new("RGB", (40, 30), (128, 128, 128))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.Base.Orientation] = orientation
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:07:08"}
    source_image.save(image_path, format=image_format, exif=exif.tobytes())

    decoded_image = decode_and_orient_image(image_path)
    record = read_source_image_record(
        DiscoveredFile(path=image_path, relative_posix_path=file_name)
    )

    assert decoded_image.size == (expected_width, expected_height)
    assert record.oriented_dimensions == FrameDimensions(
        width=expected_width,
        height=expected_height,
    )
    assert decoded_image.size == (
        record.oriented_dimensions.width,
        record.oriented_dimensions.height,
    )


@pytest.mark.parametrize(
    (
        "file_name",
        "image_format",
        "orientation",
        "expected_top_left",
        "expected_top_right",
        "expected_bottom_left",
        "expected_bottom_right",
    ),
    [
        pytest.param(
            "q1.png",
            "PNG",
            1,
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 255),
            id="png-orientation-1",
        ),
        pytest.param(
            "q2.png",
            "PNG",
            2,
            (0, 255, 0),
            (255, 0, 0),
            (255, 255, 255),
            (0, 0, 255),
            id="png-orientation-2",
        ),
        pytest.param(
            "q3.png",
            "PNG",
            3,
            (255, 255, 255),
            (0, 0, 255),
            (0, 255, 0),
            (255, 0, 0),
            id="png-orientation-3",
        ),
        pytest.param(
            "q4.png",
            "PNG",
            4,
            (0, 0, 255),
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            id="png-orientation-4",
        ),
        pytest.param(
            "q5.png",
            "PNG",
            5,
            (255, 0, 0),
            (0, 0, 255),
            (0, 255, 0),
            (255, 255, 255),
            id="png-orientation-5",
        ),
        pytest.param(
            "q6.png",
            "PNG",
            6,
            (0, 0, 255),
            (255, 0, 0),
            (255, 255, 255),
            (0, 255, 0),
            id="png-orientation-6",
        ),
        pytest.param(
            "q7.png",
            "PNG",
            7,
            (255, 255, 255),
            (0, 255, 0),
            (0, 0, 255),
            (255, 0, 0),
            id="png-orientation-7",
        ),
        pytest.param(
            "q8.png",
            "PNG",
            8,
            (0, 255, 0),
            (255, 255, 255),
            (255, 0, 0),
            (0, 0, 255),
            id="png-orientation-8",
        ),
        pytest.param(
            "q1.tif",
            "TIFF",
            1,
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 255),
            id="tiff-orientation-1",
        ),
        pytest.param(
            "q2.tif",
            "TIFF",
            2,
            (0, 255, 0),
            (255, 0, 0),
            (255, 255, 255),
            (0, 0, 255),
            id="tiff-orientation-2",
        ),
        pytest.param(
            "q3.tif",
            "TIFF",
            3,
            (255, 255, 255),
            (0, 0, 255),
            (0, 255, 0),
            (255, 0, 0),
            id="tiff-orientation-3",
        ),
        pytest.param(
            "q4.tif",
            "TIFF",
            4,
            (0, 0, 255),
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            id="tiff-orientation-4",
        ),
        pytest.param(
            "q5.tif",
            "TIFF",
            5,
            (255, 0, 0),
            (0, 0, 255),
            (0, 255, 0),
            (255, 255, 255),
            id="tiff-orientation-5",
        ),
        pytest.param(
            "q6.tif",
            "TIFF",
            6,
            (0, 0, 255),
            (255, 0, 0),
            (255, 255, 255),
            (0, 255, 0),
            id="tiff-orientation-6",
        ),
        pytest.param(
            "q7.tif",
            "TIFF",
            7,
            (255, 255, 255),
            (0, 255, 0),
            (0, 0, 255),
            (255, 0, 0),
            id="tiff-orientation-7",
        ),
        pytest.param(
            "q8.tif",
            "TIFF",
            8,
            (0, 255, 0),
            (255, 255, 255),
            (255, 0, 0),
            (0, 0, 255),
            id="tiff-orientation-8",
        ),
    ],
)
def test_decode_and_orient_image_applies_orientation_to_quadrant_colours(
    tmp_path: pathlib.Path,
    file_name: str,
    image_format: str,
    orientation: int,
    expected_top_left: tuple[int, int, int],
    expected_top_right: tuple[int, int, int],
    expected_bottom_left: tuple[int, int, int],
    expected_bottom_right: tuple[int, int, int],
) -> None:
    # Source grid: red green / blue white. A hand-rolled second rotation, and Pillow's
    # TIFF reader already applying orientation at decode, would both move these corners.
    image_path = tmp_path / file_name
    source_image = PIL.Image.new("RGB", (2, 2))
    source_image.putdata(
        [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 255),
        ]
    )
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.Base.Orientation] = orientation
    source_image.save(image_path, format=image_format, exif=exif.tobytes())

    decoded_image = decode_and_orient_image(image_path)

    assert decoded_image.size == (2, 2)
    assert decoded_image.getpixel((0, 0)) == expected_top_left
    assert decoded_image.getpixel((1, 0)) == expected_top_right
    assert decoded_image.getpixel((0, 1)) == expected_bottom_left
    assert decoded_image.getpixel((1, 1)) == expected_bottom_right


@pytest.mark.parametrize(
    ("file_name", "image_mode", "pixel_values", "expected_pixels"),
    [
        pytest.param(
            "rgba-alpha.png",
            "RGBA",
            ((255, 0, 0, 128), (255, 0, 0, 0), (0, 0, 255, 255), (10, 20, 30, 255)),
            ((128, 0, 0), (0, 0, 0), (0, 0, 255), (10, 20, 30)),
            id="rgba-half-transparent-fully-transparent-and-opaque",
        ),
        pytest.param(
            "rgba-rounding.png",
            "RGBA",
            ((200, 100, 50, 64),),
            ((50, 25, 13),),
            id="rgba-alpha-64-rounds-half-up",
        ),
        pytest.param(
            "la-alpha.png",
            "LA",
            ((255, 128), (200, 64)),
            ((128, 128, 128), (50, 50, 50)),
            id="la-alpha-128-and-64",
        ),
    ],
)
def test_decode_and_orient_image_composites_alpha_over_black(
    tmp_path: pathlib.Path,
    file_name: str,
    image_mode: str,
    pixel_values: tuple[tuple[int, ...], ...],
    expected_pixels: tuple[tuple[int, int, int], ...],
) -> None:
    image_path = tmp_path / file_name
    source_image = PIL.Image.new(image_mode, (len(pixel_values), 1))
    source_image.putdata(list(pixel_values))
    source_image.save(image_path, format="PNG")

    decoded_image = decode_and_orient_image(image_path)

    actual_pixels = [decoded_image.getpixel((column, 0)) for column in range(len(pixel_values))]
    assert actual_pixels == list(expected_pixels)


@pytest.mark.parametrize(
    ("file_name", "palette_entries", "pixel_indices", "transparency_index", "expected_pixels"),
    [
        pytest.param(
            "palette-red-transparent.png",
            (255, 0, 0, 0, 255, 0),
            (0, 1),
            0,
            ((0, 0, 0), (0, 255, 0)),
            id="transparent-palette-entry-0",
        ),
        pytest.param(
            "palette-green-transparent.png",
            (255, 0, 0, 0, 255, 0),
            (0, 1),
            1,
            ((255, 0, 0), (0, 0, 0)),
            id="transparent-palette-entry-1",
        ),
    ],
)
def test_decode_and_orient_image_composites_palette_transparency_over_black(
    tmp_path: pathlib.Path,
    file_name: str,
    palette_entries: tuple[int, ...],
    pixel_indices: tuple[int, ...],
    transparency_index: int,
    expected_pixels: tuple[tuple[int, int, int], ...],
) -> None:
    image_path = tmp_path / file_name
    source_image = PIL.Image.new("P", (len(pixel_indices), 1))
    source_image.putpalette(list(palette_entries))
    source_image.putdata(list(pixel_indices))
    source_image.save(image_path, format="PNG", transparency=transparency_index)

    decoded_image = decode_and_orient_image(image_path)

    actual_pixels = [decoded_image.getpixel((column, 0)) for column in range(len(pixel_indices))]
    assert actual_pixels == list(expected_pixels)


@pytest.mark.parametrize(
    ("image_mode", "source_samples", "expected_grey_values"),
    [
        pytest.param("I", (0, 32768, 65535), (0, 128, 255), id="i"),
        pytest.param("I;16", (0, 32768, 65535), (0, 128, 255), id="i16"),
        pytest.param("I;16B", (0, 32768, 65535), (0, 128, 255), id="i16b"),
        pytest.param("I;16L", (0, 32768, 65535), (0, 128, 255), id="i16l"),
        pytest.param("I;16N", (0, 32768, 65535), (0, 128, 255), id="i16n"),
    ],
)
def test_convert_to_srgb_downscales_every_high_bit_depth_greyscale_mode(
    image_mode: str,
    source_samples: tuple[int, ...],
    expected_grey_values: tuple[int, ...],
) -> None:
    # `point` is unsupported on the big/little-endian 16-bit modes, so the conversion
    # widens to "I" first; every mode must still reach the same 8-bit values.
    source_image = PIL.Image.new(image_mode, (len(source_samples), 1))
    source_image.putdata(list(source_samples))

    converted_image = _decode._convert_to_srgb(source_image)

    assert converted_image.mode == "RGB"
    actual_pixels = [converted_image.getpixel((column, 0)) for column in range(len(source_samples))]
    assert actual_pixels == [
        (grey_value, grey_value, grey_value) for grey_value in expected_grey_values
    ]


@pytest.mark.parametrize(
    ("file_name", "image_format", "image_mode", "source_samples", "expected_grey_values"),
    [
        pytest.param(
            "sixteen-bit.png",
            "PNG",
            "I;16",
            (0, 128, 256, 32767, 32768, 65535),
            (0, 0, 1, 127, 128, 255),
            id="png-i16-greyscale",
        ),
        pytest.param(
            "thirty-two-bit.tif",
            "TIFF",
            "I",
            (0, 128, 256, 32767, 32768, 65535),
            (0, 0, 1, 127, 128, 255),
            id="tiff-i-greyscale",
        ),
        pytest.param(
            "sixteen-bit-big-endian.tif",
            "TIFF",
            "I;16B",
            (0, 128, 256, 32767, 32768, 65535),
            (0, 0, 1, 127, 128, 255),
            id="tiff-i16b-greyscale",
        ),
    ],
)
def test_decode_and_orient_image_downscales_high_bit_depth_greyscale(
    tmp_path: pathlib.Path,
    file_name: str,
    image_format: str,
    image_mode: str,
    source_samples: tuple[int, ...],
    expected_grey_values: tuple[int, ...],
) -> None:
    # 16-bit samples scale by 1/257 so mid-tones survive; `convert("L")` truncates the
    # point function's result, so the half-step offset pins round-half-up.
    image_path = tmp_path / file_name
    source_image = PIL.Image.new(image_mode, (len(source_samples), 1))
    source_image.putdata(list(source_samples))
    source_image.save(image_path, format=image_format)

    decoded_image = decode_and_orient_image(image_path)

    assert decoded_image.mode == "RGB"
    actual_pixels = [decoded_image.getpixel((column, 0)) for column in range(len(source_samples))]
    assert actual_pixels == [
        (grey_value, grey_value, grey_value) for grey_value in expected_grey_values
    ]


@pytest.mark.parametrize(
    (
        "file_name",
        "image_format",
        "replacement_bytes",
        "tail_truncation_byte_count",
        "max_image_pixels",
        "expected_reason",
    ),
    [
        pytest.param(
            "garbage.png",
            None,
            b"this is not image data",
            None,
            None,
            "undecodable image data",
            id="plain-text-file",
        ),
        pytest.param(
            "truncated.png",
            "PNG",
            None,
            50,
            None,
            "undecodable image data",
            id="truncated-png-pixel-data",
        ),
        pytest.param(
            "truncated.jpg",
            "JPEG",
            None,
            50,
            None,
            "undecodable image data",
            id="truncated-jpeg-pixel-data",
        ),
        pytest.param(
            "truncated.tif",
            "TIFF",
            None,
            50,
            None,
            "undecodable image data",
            id="truncated-tiff-pixel-data",
        ),
        pytest.param(
            "truncated.webp",
            "WEBP",
            None,
            50,
            None,
            "undecodable image data",
            id="truncated-webp-pixel-data",
        ),
        pytest.param(
            "bomb.png",
            "PNG",
            None,
            None,
            100,
            "unsafe image dimensions",
            id="decompression-bomb-header",
        ),
    ],
)
def test_decode_and_orient_image_raises_fixed_category_for_invalid_input(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    file_name: str,
    image_format: str | None,
    replacement_bytes: bytes | None,
    tail_truncation_byte_count: int | None,
    max_image_pixels: int | None,
    expected_reason: str,
) -> None:
    image_path = tmp_path / file_name
    if replacement_bytes is not None:
        image_path.write_bytes(replacement_bytes)
    else:
        PIL.Image.new("RGB", (40, 30), (128, 128, 128)).save(image_path, format=image_format)
    if tail_truncation_byte_count is not None:
        saved_bytes = image_path.read_bytes()
        image_path.write_bytes(saved_bytes[:-tail_truncation_byte_count])
    if max_image_pixels is not None:
        monkeypatch.setattr(PIL.Image, "MAX_IMAGE_PIXELS", max_image_pixels)

    with pytest.raises(InvalidImageError) as error_info:
        decode_and_orient_image(image_path)

    raised_error = error_info.value
    assert raised_error.offending_path == image_path
    assert str(raised_error) == f"{expected_reason}: {image_path}"


@pytest.mark.parametrize(
    ("file_name", "chunk_marker", "declared_chunk_length", "pass1_accepts"),
    [
        pytest.param(
            "corrupt-idat-length.png",
            b"IDAT",
            32,
            True,
            id="corrupt-idat-length-syntax-error",
        ),
        pytest.param(
            "truncated-phys-length.png",
            b"pHYs",
            4,
            False,
            id="truncated-phys-chunk-value-error",
        ),
    ],
)
def test_decode_and_orient_image_raises_fixed_category_for_corrupt_png_chunks(
    tmp_path: pathlib.Path,
    file_name: str,
    chunk_marker: bytes,
    declared_chunk_length: int,
    pass1_accepts: bool,
) -> None:
    # A corrupted IDAT length makes the PNG chunk stream misparse pixel bytes as a chunk
    # id (SyntaxError) only when the pixels load; a pHYs length below nine bytes raises
    # ValueError while the header is parsed. Both must become fixed categories.
    image_path = tmp_path / file_name
    source_image = PIL.Image.new("RGB", (40, 30), (128, 128, 128))
    exif = PIL.Image.Exif()
    exif[PIL.ExifTags.IFD.Exif] = {0x9003: "2024:05:01 06:07:08"}
    source_image.save(image_path, format="PNG", exif=exif.tobytes(), dpi=(72, 72))
    image_bytes = image_path.read_bytes()
    chunk_length_offset = image_bytes.index(chunk_marker) - 4
    image_path.write_bytes(
        image_bytes[:chunk_length_offset]
        + struct.pack(">I", declared_chunk_length)
        + image_bytes[chunk_length_offset + 4 :]
    )
    if pass1_accepts:
        record = read_source_image_record(
            DiscoveredFile(path=image_path, relative_posix_path=file_name)
        )
        assert record.oriented_dimensions == FrameDimensions(width=40, height=30)

    with pytest.raises(InvalidImageError) as error_info:
        decode_and_orient_image(image_path)

    raised_error = error_info.value
    assert raised_error.offending_path == image_path
    assert str(raised_error) == f"undecodable image data: {image_path}"


@pytest.mark.parametrize(
    ("file_name", "tail_truncation_byte_count"),
    [
        pytest.param("valid-handle.png", None, id="successful-decode"),
        pytest.param("failing-handle.png", 50, id="failed-pixel-load"),
    ],
)
def test_decode_and_orient_image_closes_the_source_file_handle(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    file_name: str,
    tail_truncation_byte_count: int | None,
) -> None:
    image_path = tmp_path / file_name
    PIL.Image.new("RGB", (40, 30), (10, 20, 30)).save(image_path, format="PNG")
    if tail_truncation_byte_count is not None:
        saved_bytes = image_path.read_bytes()
        image_path.write_bytes(saved_bytes[:-tail_truncation_byte_count])
    opened_images: list[PIL.ImageFile.ImageFile] = []
    original_open = PIL.Image.open

    def record_open(
        fp: str | bytes | os.PathLike[str] | os.PathLike[bytes] | typing.IO[bytes],
        mode: typing.Literal["r"] = "r",
        formats: list[str] | tuple[str, ...] | None = None,
    ) -> PIL.ImageFile.ImageFile:
        opened_image = original_open(fp, mode, formats)
        opened_images.append(opened_image)
        return opened_image

    monkeypatch.setattr(PIL.Image, "open", record_open)
    if tail_truncation_byte_count is None:
        decode_and_orient_image(image_path)
    else:
        with pytest.raises(InvalidImageError):
            decode_and_orient_image(image_path)

    assert len(opened_images) == 1
    assert opened_images[0].fp is None


def test_decode_and_orient_image_returns_standalone_image(tmp_path: pathlib.Path) -> None:
    image_path = tmp_path / "standalone.png"
    PIL.Image.new("RGB", (12, 8), (40, 50, 60)).save(image_path, format="PNG")

    decoded_image = decode_and_orient_image(image_path)
    image_path.unlink()

    copied_image = decoded_image.copy()
    assert copied_image.tobytes() == decoded_image.tobytes()
    assert len(decoded_image.tobytes()) == 12 * 8 * 3
    assert decoded_image.getpixel((0, 0)) == (40, 50, 60)


def test_decode_and_orient_image_does_not_mask_post_processing_errors(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `ValueError` is inside the data-failure tuple, so only keeping the conversion
    # outside that boundary stops an internal bug from becoming "corrupt file".
    image_path = tmp_path / "post-processing.png"
    PIL.Image.new("RGB", (4, 4), (1, 2, 3)).save(image_path, format="PNG")

    def raise_internal_error(image: PIL.Image.Image) -> PIL.Image.Image:
        raise ValueError("internal post-processing bug")

    monkeypatch.setattr(_decode, "_convert_to_srgb", raise_internal_error)

    with pytest.raises(ValueError, match="internal post-processing bug"):
        decode_and_orient_image(image_path)
