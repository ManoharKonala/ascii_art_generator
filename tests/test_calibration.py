import numpy as np
import pytest
from PIL import Image, ImageDraw

from ascii_studio import calibration
from ascii_studio.calibration import (
    FALLBACK_CHAR_DENSITIES,
    _measure_single_glyph_coverage,
    build_char_lut,
    calibrate_characters,
    font_supports_glyph,
    measure_font_metrics,
    resolve_braille_font,
    resolve_monospace_font,
)


def test_calibrate_characters_orders_ascending_and_deduplicates():
    chars, densities = calibrate_characters("@@  ..", auto_calibrate=True)
    assert len(chars) == 3
    assert chars[0] == " "
    assert densities[0] == 0.0
    assert np.isclose(densities[-1], 1.0)
    assert np.all(np.diff(densities) >= 0)


def test_calibrate_characters_empty_falls_back_cleanly():
    chars, densities = calibrate_characters("")
    assert len(chars) > 1
    assert chars[0] == " "
    assert len(chars) == len(densities)


def test_fallback_density_dict_has_unique_block_values():
    # Regression test: previously '▄', '▊', '▋' were defined twice with inconsistent values
    assert FALLBACK_CHAR_DENSITIES["▄"] < FALLBACK_CHAR_DENSITIES["█"]
    assert FALLBACK_CHAR_DENSITIES["▋"] < FALLBACK_CHAR_DENSITIES["▊"]


def test_measure_font_metrics_returns_sensible_aspect_ratio():
    cell_w, line_h, aspect = measure_font_metrics()
    assert cell_w > 0
    assert line_h > cell_w
    assert 0.35 <= aspect <= 0.85


def test_build_char_lut_maps_full_uint8_range():
    chars, densities = calibrate_characters(" .:-=+*#%@")
    lut = build_char_lut(chars, densities, use_s_curve=True)
    assert lut.shape == (256,)
    assert lut[0] == 0
    assert lut[255] == len(chars) - 1


def test_measure_single_glyph_coverage_notdef_falls_back_on_unified_scale(monkeypatch):
    font = resolve_monospace_font()
    if not font_supports_glyph(font, "◐"):
        density = _measure_single_glyph_coverage("◐", font)
        assert np.isclose(density, FALLBACK_CHAR_DENSITIES["◐"])
        chars, _ = calibrate_characters(".◐█", auto_calibrate=True)
        assert chars.index("◐") > chars.index(".")

    # Also test .notdef fallback deterministically regardless of installed system fonts
    tofu_crop = np.ones((14, 10), dtype=np.float32)
    dot_crop = np.zeros((4, 4), dtype=np.float32)
    dot_crop[1:3, 1:3] = 1.0
    block_crop = np.ones((20, 12), dtype=np.float32)

    def _fake_render(ch, _font, pad=8, min_canvas=64):
        crop = {
            "\uffff": tofu_crop,
            "◐": tofu_crop,
            ".": dot_crop,
            "█": block_crop,
        }[ch]
        full = np.zeros((min_canvas, min_canvas), dtype=np.float32)
        full[: crop.shape[0], : crop.shape[1]] = crop
        return full, crop

    calibration._get_notdef_signature.cache_clear()
    try:
        monkeypatch.setattr(calibration, "_render_glyph_bitmap", _fake_render)
        fake_font = object()
        assert font_supports_glyph(fake_font, "◐") is False  # type: ignore[arg-type]
        assert font_supports_glyph(fake_font, ".") is True  # type: ignore[arg-type]
        d_tofu = _measure_single_glyph_coverage("◐", fake_font)  # type: ignore[arg-type]
        d_dot = _measure_single_glyph_coverage(".", fake_font)  # type: ignore[arg-type]
        assert np.isclose(d_tofu, FALLBACK_CHAR_DENSITIES["◐"])
        assert d_tofu > d_dot
    finally:
        calibration._get_notdef_signature.cache_clear()


def test_calibrate_characters_no_clipping_and_block_ordering():
    font = resolve_monospace_font(size=28)
    for ch in ("░", "▒", "▓", "█"):
        full_arr, _ = calibration._render_glyph_bitmap(ch, font)
        # Verify padded canvas has zero ink along all 4 outer edges (no clipping)
        edge_ink = (
            float(full_arr[0, :].sum())
            + float(full_arr[-1, :].sum())
            + float(full_arr[:, 0].sum())
            + float(full_arr[:, -1].sum())
        )
        assert edge_ink == 0.0

    chars, densities = calibrate_characters("░▒▓█ ", auto_calibrate=True)
    assert chars[0] == " "
    assert np.isclose(densities[-1], 1.0)
    assert chars.index("░") < chars.index("▒") < chars.index("▓")
    assert chars.index("▒") < chars.index("█")
    assert not densities.flags.writeable
    with pytest.raises(ValueError):
        densities[0] = 0.5


def test_resolve_braille_font_supports_distinct_braille_or_none(monkeypatch):
    braille_font = resolve_braille_font()
    if braille_font is not None:
        assert font_supports_glyph(braille_font, "\u2801")
        assert font_supports_glyph(braille_font, "\u28ff")
        img1 = Image.new("L", (48, 48), 0)
        img2 = Image.new("L", (48, 48), 0)
        ImageDraw.Draw(img1).text((8, 8), "\u2801", fill=255, font=braille_font)
        ImageDraw.Draw(img2).text((8, 8), "\u28ff", fill=255, font=braille_font)
        assert not np.array_equal(np.asarray(img1), np.asarray(img2))

    # When no TrueType font loads, resolve_braille_font must cleanly return None
    resolve_braille_font.cache_clear()
    try:
        def _fail_truetype(*args, **kwargs):
            raise OSError("missing font")

        monkeypatch.setattr(calibration.ImageFont, "truetype", _fail_truetype)
        assert resolve_braille_font("missing.ttf", size=24) is None
    finally:
        resolve_braille_font.cache_clear()


def test_measure_font_metrics_uses_advance_width():
    font = resolve_monospace_font(size=24)
    cell_w, line_h, aspect = measure_font_metrics(size=24)
    if hasattr(font, "getlength"):
        assert np.isclose(cell_w, float(font.getlength("M")), atol=0.5)
    assert line_h > cell_w
    assert 0.35 <= aspect <= 0.85
