"""Verify the bundled monospace font loader and its packaged assets."""

import importlib.resources

import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont
import pytest

from i2v._fonts import load_monospace_font

# Asset filenames as they appear inside the ``i2v.assets`` package.
FONT_ASSET_NAME = "DejaVuSansMono.ttf"
LICENSE_ASSET_NAME = "LICENSE-DejaVu.txt"
# Full white is the only ink value on the grayscale render canvas.
TEXT_FILL_VALUE = 255
# Wide and tall enough that a single glyph at 32 px is never clipped.
RENDER_CANVAS_SIZE = (256, 64)
# Origin keeps ascenders and descenders away from the canvas edges.
RENDER_ORIGIN = (8, 8)
# Private-use codepoint with no glyph in DejaVu Sans Mono: renders as the tofu box.
UNDEFINED_CODEPOINT = "\ue123"


@pytest.mark.parametrize(
    "pixel_size",
    [
        pytest.param(0, id="zero"),
        pytest.param(-3, id="negative"),
    ],
)
def test_load_monospace_font_rejects_pixel_size_below_one(pixel_size: int) -> None:
    with pytest.raises(ValueError):
        load_monospace_font(pixel_size)


def test_smallest_legal_pixel_size_yields_a_usable_font() -> None:
    font = load_monospace_font(1)

    assert isinstance(font, PIL.ImageFont.FreeTypeFont)
    assert font.getlength("0") > 0


@pytest.mark.parametrize(
    "pixel_size",
    [
        pytest.param(12, id="twelve"),
        pytest.param(32, id="thirty-two"),
    ],
)
def test_advance_width_is_identical_for_narrow_and_wide_glyphs(pixel_size: int) -> None:
    font = load_monospace_font(pixel_size)

    assert font.getlength("i") == font.getlength("W") == font.getlength("0")


def test_repeated_calls_for_the_same_size_return_the_cached_font() -> None:
    assert load_monospace_font(24) is load_monospace_font(24)


@pytest.mark.parametrize(
    "glyph",
    [
        pytest.param("Ü", id="latin-capital-u-with-diaeresis"),
        pytest.param("·", id="middle-dot"),
        pytest.param("→", id="rightwards-arrow"),
        pytest.param("0", id="ascii-digit-zero"),
        pytest.param("1", id="ascii-digit-one"),
        pytest.param("2", id="ascii-digit-two"),
        pytest.param("3", id="ascii-digit-three"),
        pytest.param("4", id="ascii-digit-four"),
        pytest.param("5", id="ascii-digit-five"),
        pytest.param("6", id="ascii-digit-six"),
        pytest.param("7", id="ascii-digit-seven"),
        pytest.param("8", id="ascii-digit-eight"),
        pytest.param("9", id="ascii-digit-nine"),
        pytest.param("a", id="ascii-letter-a"),
        pytest.param("z", id="ascii-letter-z"),
        pytest.param("A", id="ascii-letter-upper-a"),
        pytest.param("Z", id="ascii-letter-upper-z"),
        pytest.param("i", id="ascii-letter-narrow-i"),
        pytest.param("W", id="ascii-letter-wide-w"),
    ],
)
def test_required_glyphs_render_ink_distinct_from_an_undefined_codepoint(glyph: str) -> None:
    font = load_monospace_font(32)
    rendered_image = PIL.Image.new("L", RENDER_CANVAS_SIZE)
    undefined_image = PIL.Image.new("L", RENDER_CANVAS_SIZE)

    PIL.ImageDraw.Draw(rendered_image).text(RENDER_ORIGIN, glyph, fill=TEXT_FILL_VALUE, font=font)
    PIL.ImageDraw.Draw(undefined_image).text(
        RENDER_ORIGIN, UNDEFINED_CODEPOINT, fill=TEXT_FILL_VALUE, font=font
    )

    assert rendered_image.getbbox() is not None
    assert rendered_image.tobytes() != undefined_image.tobytes()


def test_font_asset_is_packaged_and_non_empty() -> None:
    font_asset = importlib.resources.files("i2v.assets").joinpath(FONT_ASSET_NAME)

    assert font_asset.is_file()
    assert len(font_asset.read_bytes()) > 0


def test_license_asset_is_packaged_and_names_the_font_family() -> None:
    license_asset = importlib.resources.files("i2v.assets").joinpath(LICENSE_ASSET_NAME)

    assert license_asset.is_file()
    assert "DejaVu" in license_asset.read_text(encoding="utf-8")
