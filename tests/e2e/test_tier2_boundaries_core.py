"""Tier 2 E2E boundary, corner-case, and negative tests for core engine (F1-F5)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from ascii_studio.calibration import (
    build_char_lut,
    calibrate_characters,
    measure_font_metrics,
    resolve_monospace_font,
)
from ascii_studio.config import COLOR_PALETTES, RENDER_MODES, RenderConfig
from ascii_studio.pipeline import (
    adjust_tone,
    apply_artistic_style,
    enhance_gray,
    floyd_steinberg_dither,
    load_image_rgb,
    preprocess_image,
)
from ascii_studio.renderers import render_image

from .conftest import R2_REQUIRED_STYLES, make_gradient_rgb

pytestmark = pytest.mark.tier2


# ---------------------------------------------------------------------------
# F1: Calibration & Font Metrics Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f1_empty_charset_fallback() -> None:
    chars, densities = calibrate_characters("")
    assert len(chars) >= 2
    assert len(chars) == len(densities)
    assert np.all(np.isfinite(densities))


def test_t2_f1_single_and_duplicate_charsets() -> None:
    single_chars, single_densities = calibrate_characters("@@@@")
    assert single_chars == ("@",)
    assert float(single_densities[0]) == 0.0
    lut = build_char_lut(single_chars, single_densities)
    assert np.all(lut == 0)

    dedup_chars, dedup_densities = calibrate_characters("..@@  ")
    assert len(dedup_chars) == 3
    assert set(dedup_chars) == {".", "@", " "}
    assert len(dedup_densities) == 3


def test_t2_f1_nonexistent_font_path_fallback() -> None:
    bad_path = "/nonexistent/directory/missing_font_xyz.ttf"
    font = resolve_monospace_font(bad_path, size=18)
    assert font is not None
    cell_w, line_h, aspect = measure_font_metrics(bad_path, size=18)
    assert cell_w > 0 and line_h > 0
    assert 0.35 <= aspect <= 0.85


def test_t2_f1_extreme_font_sizes_metrics() -> None:
    for size in (4, 72):
        cell_w, line_h, aspect = measure_font_metrics(size=size)
        assert np.isfinite(cell_w) and cell_w > 0.0
        assert np.isfinite(line_h) and line_h > 0.0
        assert 0.35 <= aspect <= 0.85


def test_t2_f1_mixed_ascii_unicode_calibration_scale() -> None:
    chars, densities = calibrate_characters(" .@█▓░", auto_calibrate=True)
    assert chars[0] == " "
    assert chars.index("█") > chars.index(".")
    assert float(densities[chars.index("█")]) > float(densities[chars.index(".")])


# ---------------------------------------------------------------------------
# F2: Preprocessing & Samples Boundaries (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f2_1x1_and_2x2_tiny_images() -> None:
    for shape in ((1, 1, 3), (2, 2, 3)):
        arr = np.full(shape, 128, dtype=np.uint8)
        loaded = load_image_rgb(arr)
        assert loaded.shape == shape
        for mode in ("ascii", "braille"):
            res = render_image(
                loaded, RenderConfig(width=8, render_mode=mode, crop_to_face=False)
            )
            assert res.width == 8
            assert res.height >= 1


def test_t2_f2_extreme_aspect_ratio_images() -> None:
    for arr in (
        np.full((1, 120, 3), 180, dtype=np.uint8),
        np.full((120, 1, 3), 90, dtype=np.uint8),
    ):
        cfg = RenderConfig(width=16, render_mode="ascii", crop_to_face=False)
        styled, toned, aspect, _ = preprocess_image(arr, cfg)
        assert styled.shape == arr.shape
        assert toned.shape == arr.shape[:2]
        assert 0.2 <= aspect <= 2.0
        res = render_image(arr, cfg)
        assert res.width == 16
        assert res.height >= 1


def test_t2_f2_single_channel_and_alpha_modes() -> None:
    gray_3d = np.full((16, 16, 1), 175, dtype=np.uint8)
    loaded_3d = load_image_rgb(gray_3d)
    assert loaded_3d.shape == (16, 16, 3)
    assert tuple(int(v) for v in loaded_3d[0, 0]) == (175, 175, 175)

    la_img = Image.new("LA", (16, 16), (200, 0))
    for y in range(6, 10):
        for x in range(6, 10):
            la_img.putpixel((x, y), (200, 255))
    loaded_la = load_image_rgb(la_img)
    assert loaded_la.shape == (16, 16, 3)
    assert tuple(int(v) for v in loaded_la[0, 0]) == (0, 0, 0)
    assert tuple(int(v) for v in loaded_la[8, 8]) == (200, 200, 200)

    pa_img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    pa_img.putpixel((8, 8), (220, 120, 40, 255))
    p_trans = pa_img.convert("P")
    loaded_p = load_image_rgb(p_trans)
    assert loaded_p.shape == (16, 16, 3) and loaded_p.dtype == np.uint8


def test_t2_f2_zero_and_extreme_tone_params() -> None:
    gray = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (16, 1))
    enh = enhance_gray(gray, clahe_clip_limit=1.0, bilateral_d=0, unsharp_strength=0.0)
    assert enh.dtype == np.uint8 and np.array_equal(enh, gray)

    for kwargs in (
        {"brightness": -1.0, "contrast": 0.0, "gamma": 0.05},
        {"brightness": 1.0, "contrast": 5.0, "gamma": 4.0, "invert": True},
    ):
        out = adjust_tone(enh, **kwargs)
        assert out.shape == gray.shape
        assert out.dtype == np.uint8
        assert int(out.min()) >= 0 and int(out.max()) <= 255


def test_t2_f2_missing_image_file_and_unknown_sample() -> None:
    from ascii_studio.pipeline import make_sample_image

    with pytest.raises(FileNotFoundError):
        load_image_rgb("definitely_missing_image_xyz_999.png")

    with pytest.raises(ValueError):
        make_sample_image("nonexistent_sample_xyz_999")


def test_t2_f2_floyd_steinberg_flat_and_levels1() -> None:
    zeros = np.zeros((8, 8), dtype=np.float32)
    ones = np.ones((8, 8), dtype=np.float32)
    assert np.allclose(floyd_steinberg_dither(zeros, levels=4), 0.0)
    assert np.allclose(floyd_steinberg_dither(ones, levels=4), 1.0)
    lvl1 = floyd_steinberg_dither(np.full((8, 8), 0.5, dtype=np.float32), levels=1)
    assert np.allclose(lvl1, 0.0)


# ---------------------------------------------------------------------------
# F3: Rendering Modes Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f3_1x1_and_2x2_across_all_render_modes() -> None:
    for shape in ((1, 1, 3), (2, 2, 3)):
        arr = np.full(shape, 140, dtype=np.uint8)
        for mode in RENDER_MODES:
            res = render_image(arr, RenderConfig(width=8, render_mode=mode, crop_to_face=False))
            assert res.width == 8
            assert res.height >= 1
            assert all(len(line) == 8 for line in res.lines)


def test_t2_f3_solid_black_and_solid_white_images() -> None:
    for fill_val in (0, 255):
        arr = np.full((32, 32, 3), fill_val, dtype=np.uint8)
        for mode in RENDER_MODES:
            res = render_image(
                arr,
                RenderConfig(
                    width=16, render_mode=mode, color_mode="true_color", crop_to_face=False
                ),
            )
            assert res.width == 16
            assert res.height >= 1
            assert res.fg_rgb is not None


def test_t2_f3_colored_half_block_honors_tone_invert_dither() -> None:
    img = make_gradient_rgb(64, 48)
    base = render_image(
        img,
        RenderConfig(
            width=24, render_mode="half_block", color_mode="true_color", crop_to_face=False
        ),
    )
    inverted = render_image(
        img,
        RenderConfig(
            width=24,
            render_mode="half_block",
            color_mode="true_color",
            invert=True,
            crop_to_face=False,
        ),
    )
    bright = render_image(
        img,
        RenderConfig(
            width=24,
            render_mode="half_block",
            color_mode="true_color",
            brightness=0.35,
            crop_to_face=False,
        ),
    )
    assert base.fg_rgb is not None and inverted.fg_rgb is not None and bright.fg_rgb is not None
    assert not np.array_equal(base.fg_rgb, inverted.fg_rgb)
    assert not np.array_equal(base.fg_rgb, bright.fg_rgb)


def test_t2_f3_minimum_and_maximum_width() -> None:
    img = make_gradient_rgb(64, 48)
    for w in (8, 600):
        for mode in ("ascii", "half_block", "braille", "quadrant"):
            res = render_image(img, RenderConfig(width=w, render_mode=mode, crop_to_face=False))
            assert res.width == w
            assert all(len(line) == w for line in res.lines)


def test_t2_f3_invalid_render_mode_rejected() -> None:
    with pytest.raises(ValueError):
        RenderConfig(render_mode="nonexistent_render_mode")


# ---------------------------------------------------------------------------
# F4: Artistic Styles, Presets & RenderConfig Boundaries (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f4_minimalist_under_8_pixels() -> None:
    for shape in ((1, 1, 3), (2, 2, 3), (3, 2, 3)):
        arr = np.arange(int(np.prod(shape)), dtype=np.uint8).reshape(shape)
        out = apply_artistic_style(arr, "minimalist")
        assert out.shape == shape
        assert out.dtype == np.uint8


def test_t2_f4_abstract_1px_dimensions() -> None:
    for shape in ((1, 20, 3), (20, 1, 3), (1, 1, 3)):
        arr = np.full(shape, 110, dtype=np.uint8)
        out = apply_artistic_style(arr, "abstract")
        assert out.shape == shape
        assert out.dtype == np.uint8


def test_t2_f4_new_styles_tiny_images() -> None:
    for style in R2_REQUIRED_STYLES:
        for shape in ((1, 1, 3), (2, 2, 3), (1, 16, 3)):
            arr = np.full(shape, 128, dtype=np.uint8)
            out = apply_artistic_style(arr, style)
            assert out.shape == shape
            assert out.dtype == np.uint8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 7},
        {"width": 601},
        {"gamma": 0.0},
        {"gamma": -1.0},
        {"aspect_ratio": 0.19},
        {"aspect_ratio": 2.01},
        {"contrast": -0.5},
        {"bilateral_d": -1},
        {"unsharp_strength": -1.0},
        {"directional_threshold": 1.5},
    ],
)
def test_t2_f4_render_config_invalid_bounds(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        RenderConfig(**kwargs)


def test_t2_f4_unknown_style_and_preset_rejected() -> None:
    with pytest.raises(ValueError):
        RenderConfig(artistic_style="unknown_style_xyz")
    with pytest.raises(ValueError):
        RenderConfig.from_preset("unknown_preset_xyz")


def test_t2_f4_from_dict_unknown_and_none_custom_chars() -> None:
    cfg = RenderConfig.from_dict(
        {
            "width": 40,
            "character_set": "custom",
            "custom_chars": None,
            "extra_ignored_key": "ignored",
        }
    )
    assert cfg.width == 40
    resolved = cfg.resolve_charset()
    assert isinstance(resolved, str) and len(resolved) > 0


# ---------------------------------------------------------------------------
# F5: Color Modes & Palettes Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f5_invalid_color_mode_and_palette() -> None:
    with pytest.raises(ValueError):
        RenderConfig(color_mode="bad_color_mode")
    with pytest.raises(ValueError):
        RenderConfig(color_palette="bad_palette_name")


def test_t2_f5_palette_mode_honors_invert_and_tone() -> None:
    img = make_gradient_rgb(64, 48)
    normal = render_image(
        img,
        RenderConfig(
            width=28,
            color_mode="palette",
            color_palette="fire",
            invert=False,
            crop_to_face=False,
        ),
    )
    inverted = render_image(
        img,
        RenderConfig(
            width=28,
            color_mode="palette",
            color_palette="fire",
            invert=True,
            crop_to_face=False,
        ),
    )
    assert normal.fg_rgb is not None and inverted.fg_rgb is not None
    assert not np.array_equal(normal.fg_rgb, inverted.fg_rgb)


def test_t2_f5_hard_palette_stepped_quantization() -> None:
    ramp = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (16, 1))
    rgb = np.stack([ramp, ramp, ramp], axis=-1)
    for pal_name, stops in COLOR_PALETTES.items():
        res = render_image(
            rgb,
            RenderConfig(
                width=64,
                color_mode="palette",
                color_palette=pal_name,
                smooth_palette=False,
                crop_to_face=False,
            ),
        )
        assert res.fg_rgb is not None
        unique = {tuple(int(v) for v in px) for px in res.fg_rgb.reshape(-1, 3)}
        assert unique.issubset(set(stops))


def test_t2_f5_palette_density_with_single_char_charset() -> None:
    img = make_gradient_rgb(48, 36)
    res = render_image(
        img,
        RenderConfig(
            width=24,
            character_set="custom",
            custom_chars="#",
            color_mode="palette_density",
            color_palette="ocean",
            crop_to_face=False,
        ),
    )
    assert res.fg_rgb is not None
    assert res.fg_rgb.shape == (res.height, res.width, 3)
    assert res.fg_rgb.dtype == np.uint8


def test_t2_f5_monochrome_ignores_palette_setting() -> None:
    img = make_gradient_rgb(48, 36)
    r1 = render_image(
        img,
        RenderConfig(width=24, color_mode="none", color_palette="fire", crop_to_face=False),
    )
    r2 = render_image(
        img,
        RenderConfig(width=24, color_mode="none", color_palette="ocean", crop_to_face=False),
    )
    assert r1.fg_rgb is None and r1.bg_rgb is None
    assert r2.fg_rgb is None and r2.bg_rgb is None
    assert r1.text == r2.text
