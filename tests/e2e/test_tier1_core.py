"""Tier 1 E2E tests for core engine feature areas F1-F5."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ascii_studio.calibration import build_char_lut, calibrate_characters, measure_font_metrics
from ascii_studio.config import (
    ARTISTIC_STYLES,
    COLOR_PALETTES,
    PRESETS,
    RENDER_MODES,
    ASCIIRenderResult,
    RenderConfig,
)
from ascii_studio.exporters import export_ansi, render_to_pil_image
from ascii_studio.pipeline import (
    adjust_tone,
    apply_artistic_style,
    compute_edge_boost,
    compute_sobel_gradients,
    enhance_gray,
    floyd_steinberg_dither,
    load_image_rgb,
    perceptual_luminance,
)
from ascii_studio.renderers import render_image

from .conftest import (
    BASELINE_STYLES,
    R2_REQUIRED_MODES,
    R2_REQUIRED_STYLES,
    make_exif_rotated_jpeg,
    make_gradient_rgb,
    make_shapes_rgb,
    save_rgb_png,
)

pytestmark = pytest.mark.tier1


# ---------------------------------------------------------------------------
# F1: Calibration & Font Metrics (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f1_measure_font_metrics_bounds() -> None:
    for size in (16, 24):
        cell_w, line_h, aspect = measure_font_metrics(size=size)
        assert cell_w > 0.0
        assert line_h > cell_w
        assert 0.35 <= aspect <= 0.85


def test_t1_f1_calibrate_characters_monotonic_order() -> None:
    ramp = " .:-=+*#%@"
    for auto in (True, False):
        chars, densities = calibrate_characters(ramp, auto_calibrate=auto)
        assert len(chars) == len(ramp)
        assert set(chars) == set(ramp)
        assert chars[0] == " "
        assert float(densities[0]) == pytest.approx(0.0, abs=1e-5)
        assert float(densities[-1]) == pytest.approx(1.0, abs=1e-5)
        assert np.all(np.diff(densities) >= -1e-6)


def test_t1_f1_build_char_lut_mapping() -> None:
    chars, densities = calibrate_characters(" .:-=+*#%@", auto_calibrate=False)
    for use_s_curve in (True, False):
        lut = build_char_lut(chars, densities, use_s_curve=use_s_curve)
        assert lut.shape == (256,)
        assert lut.dtype == np.int32
        assert int(lut.min()) >= 0
        assert int(lut.max()) <= len(chars) - 1
        assert lut[0] <= lut[128] <= lut[255]


def test_t1_f1_unicode_blocks_calibrate_distinctly() -> None:
    for charset in (" ░▒▓█", " ▖▝▟█"):
        chars, densities = calibrate_characters(charset, auto_calibrate=True)
        assert len(chars) == len(charset)
        assert chars[0] == " "
        assert float(densities[chars.index("█")]) > 0.8


def test_t1_f1_braille_pil_rendering_not_tofu() -> None:
    res_a = ASCIIRenderResult(lines=("\u2801\u2803", "\u2807\u280f"), mode="braille")
    res_b = ASCIIRenderResult(lines=("\u28ff\u28fe", "\u28f8\u28e0"), mode="braille")
    img_a = np.asarray(render_to_pil_image(res_a, font_size=14))
    img_b = np.asarray(render_to_pil_image(res_b, font_size=14))
    assert img_a.std() > 0.0
    assert img_b.std() > 0.0
    assert not np.array_equal(img_a, img_b)


# ---------------------------------------------------------------------------
# F2: Preprocessing, Tone/Edge/Dither & Samples (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f2_load_image_rgb_sources(tmp_path: Path) -> None:
    rgb = make_shapes_rgb(64, 48)
    png_path = save_rgb_png(rgb, tmp_path / "src.png")
    pil_img = Image.fromarray(rgb, mode="RGB")

    from_str = load_image_rgb(str(png_path))
    from_path = load_image_rgb(png_path)
    from_pil = load_image_rgb(pil_img)
    from_arr = load_image_rgb(rgb)

    for loaded in (from_str, from_path, from_pil, from_arr):
        assert loaded.shape == (48, 64, 3)
        assert loaded.dtype == np.uint8
        assert np.array_equal(loaded, rgb)


def test_t1_f2_perceptual_luminance_bt709() -> None:
    patch = np.zeros((3, 3, 3), dtype=np.uint8)
    patch[0, :] = (255, 0, 0)
    patch[1, :] = (0, 255, 0)
    patch[2, :] = (0, 0, 255)
    lum = perceptual_luminance(patch)
    assert lum.shape == (3, 3)
    assert lum.dtype == np.uint8
    assert int(lum[1, 0]) > int(lum[0, 0]) > int(lum[2, 0])
    assert abs(int(lum[0, 0]) - round(0.2126 * 255)) <= 1
    assert abs(int(lum[1, 0]) - round(0.7152 * 255)) <= 1
    assert abs(int(lum[2, 0]) - round(0.0722 * 255)) <= 1


def test_t1_f2_tone_and_enhance_pipeline() -> None:
    ramp = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (32, 1))
    enhanced = enhance_gray(ramp, clahe_clip_limit=2.5, bilateral_d=5, unsharp_strength=1.0)
    assert enhanced.shape == (32, 64)
    assert enhanced.dtype == np.uint8

    toned = adjust_tone(enhanced, brightness=0.05, contrast=1.2, gamma=1.4, invert=False)
    inverted = adjust_tone(enhanced, brightness=0.05, contrast=1.2, gamma=1.4, invert=True)
    assert int(toned[0, -1]) > int(toned[0, 0])
    assert int(inverted[0, 0]) > int(inverted[0, -1])


def test_t1_f2_edges_sobel_and_dither() -> None:
    gray = np.zeros((48, 48), dtype=np.uint8)
    gray[12:36, 12:36] = 255

    boost = compute_edge_boost(gray, edge_strength=0.4)
    assert boost.shape == (48, 48)
    assert float(boost.max()) > 0.0

    mag, angle = compute_sobel_gradients(gray)
    assert mag.shape == (48, 48)
    assert float(mag.min()) >= 0.0 and float(mag.max()) <= 1.0 + 1e-6
    assert float(angle.min()) >= -np.pi - 1e-5 and float(angle.max()) <= np.pi + 1e-5

    ramp = np.tile(np.linspace(0.0, 1.0, 32, dtype=np.float32), (16, 1))
    dithered = floyd_steinberg_dither(ramp, levels=4)
    assert dithered.shape == (16, 32)
    assert float(dithered.min()) >= 0.0 and float(dithered.max()) <= 1.0
    assert len(np.unique(np.round(dithered * 3.0))) <= 4


def test_t1_f2_exif_orientation_and_rgba_composite(tmp_path: Path) -> None:
    exif_jpg = make_exif_rotated_jpeg(tmp_path / "exif.jpg", raw_width=80, raw_height=40)
    rotated = load_image_rgb(exif_jpg)
    assert rotated.shape == (80, 40, 3)

    rgba = Image.new("RGBA", (24, 24), (0, 0, 0, 0))
    for y in range(8, 16):
        for x in range(8, 16):
            rgba.putpixel((x, y), (200, 100, 50, 255))
    loaded_rgba = load_image_rgb(rgba)
    assert loaded_rgba.shape == (24, 24, 3)
    assert tuple(int(v) for v in loaded_rgba[0, 0]) == (0, 0, 0)
    assert tuple(int(v) for v in loaded_rgba[12, 12]) == (200, 100, 50)


def test_t1_f2_make_sample_image_deterministic() -> None:
    from ascii_studio.pipeline import make_sample_image

    img1 = make_sample_image("portrait_demo", width=320, height=240)
    img2 = make_sample_image("portrait_demo", width=320, height=240)
    assert img1.shape == (240, 320, 3)
    assert img1.dtype == np.uint8
    assert np.array_equal(img1, img2)
    assert float(img1.std()) > 5.0


# ---------------------------------------------------------------------------
# F3: Rendering Modes (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f3_dynamic_render_modes_and_minimum_count() -> None:
    assert len(RENDER_MODES) >= 6
    for required in ("ascii", "directional", "half_block", "braille", *R2_REQUIRED_MODES):
        assert required in RENDER_MODES

    img = make_shapes_rgb(96, 72)
    for mode in RENDER_MODES:
        cfg = RenderConfig(width=32, render_mode=mode, color_mode="true_color", crop_to_face=False)
        res = render_image(img, cfg)
        assert res.mode == mode
        assert res.width == 32
        assert res.height >= 1
        assert all(len(line) == res.width for line in res.lines)
        assert res.elapsed_ms >= 0.0


def test_t1_f3_ascii_and_directional_structure() -> None:
    box = np.zeros((80, 80, 3), dtype=np.uint8)
    box[20:60, 20:60] = 255

    ascii_res = render_image(
        box, RenderConfig(width=40, render_mode="ascii", crop_to_face=False)
    )
    dir_res = render_image(
        box,
        RenderConfig(
            width=40,
            render_mode="directional",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            directional_threshold=0.25,
            crop_to_face=False,
        ),
    )
    assert ascii_res.width == 40
    assert dir_res.width == 40
    assert "|" in dir_res.text and "-" in dir_res.text


def test_t1_f3_half_block_and_braille_glyphs() -> None:
    img = make_gradient_rgb(80, 60)
    hb_color = render_image(
        img,
        RenderConfig(
            width=36, render_mode="half_block", color_mode="true_color", crop_to_face=False
        ),
    )
    assert set("".join(hb_color.lines)) == {"▀"}
    assert hb_color.fg_rgb is not None and hb_color.bg_rgb is not None

    hb_mono = render_image(
        img, RenderConfig(width=36, render_mode="half_block", color_mode="none", crop_to_face=False)
    )
    assert hb_mono.fg_rgb is None
    assert set("".join(hb_mono.lines)).issubset({" ", "▄", "▀", "█"})

    braille = render_image(
        img, RenderConfig(width=36, render_mode="braille", dither=True, crop_to_face=False)
    )
    assert all(0x2800 <= ord(ch) <= 0x28FF for ch in "".join(braille.lines))


def test_t1_f3_quadrant_mode_2x2_subpixels() -> None:
    assert "quadrant" in RENDER_MODES
    img = make_shapes_rgb(80, 60)
    quadrant_glyphs = set(" ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█")

    for color_mode in ("none", "true_color"):
        res = render_image(
            img,
            RenderConfig(
                width=32, render_mode="quadrant", color_mode=color_mode, crop_to_face=False
            ),
        )
        assert res.width == 32
        assert res.height >= 1
        assert set("".join(res.lines)).issubset(quadrant_glyphs)
        if color_mode == "true_color":
            assert res.fg_rgb is not None
            assert res.bg_rgb is not None
            assert res.fg_rgb.shape == (res.height, res.width, 3)
            assert res.bg_rgb.shape == (res.height, res.width, 3)


def test_t1_f3_box_edge_mode_connected_lines() -> None:
    assert "box_edge" in RENDER_MODES
    box = np.zeros((96, 96, 3), dtype=np.uint8)
    box[20:76, 20:76] = 255
    res = render_image(
        box,
        RenderConfig(
            width=40,
            render_mode="box_edge",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            crop_to_face=False,
        ),
    )
    box_glyphs = set(" ─│┌┐└┘├┤┬┴┼╱╲╳═║╔╗╚╝╭╮╰╯/\\X")
    chars = set("".join(res.lines))
    assert res.width == 40
    assert chars - {" "}  # emits visible line/edge characters
    assert chars.issubset(box_glyphs)


def test_t1_f3_halftone_mode_tonal_dots() -> None:
    assert "halftone" in RENDER_MODES
    ramp = np.tile(np.linspace(0, 255, 120, dtype=np.uint8), (60, 1))
    rgb_ramp = np.stack([ramp, ramp, ramp], axis=-1)
    res = render_image(
        rgb_ramp,
        RenderConfig(
            width=40,
            render_mode="halftone",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            crop_to_face=False,
        ),
    )
    assert res.width == 40
    assert res.height >= 1
    left_chars = "".join(line[:10] for line in res.lines)
    right_chars = "".join(line[-10:] for line in res.lines)
    assert left_chars != right_chars


# ---------------------------------------------------------------------------
# F4: Artistic Styles, Presets & RenderConfig (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f4_dynamic_artistic_styles_and_minimum_count() -> None:
    assert len(ARTISTIC_STYLES) >= 12
    for style in (*BASELINE_STYLES, *R2_REQUIRED_STYLES):
        assert style in ARTISTIC_STYLES

    img = make_shapes_rgb(64, 48)
    for style in ARTISTIC_STYLES:
        out = apply_artistic_style(img, style)
        assert out.shape == img.shape
        assert out.dtype == np.uint8


def test_t1_f4_new_styles_produce_distinct_outputs() -> None:
    img = make_shapes_rgb(80, 60)
    base = apply_artistic_style(img, "photorealistic")
    outputs = {style: apply_artistic_style(img, style) for style in R2_REQUIRED_STYLES}

    for style, arr in outputs.items():
        assert not np.array_equal(arr, base), f"{style} matched photorealistic unchanged"

    styles = list(outputs)
    for i, s1 in enumerate(styles):
        for s2 in styles[i + 1 :]:
            assert not np.array_equal(outputs[s1], outputs[s2]), f"{s1} and {s2} identical"


def test_t1_f4_presets_all_valid_and_render() -> None:
    assert len(PRESETS) >= 7
    img = make_gradient_rgb(80, 60)
    for name in PRESETS:
        cfg = RenderConfig.from_preset(name, width=32, crop_to_face=False)
        res = render_image(img, cfg)
        assert res.width == 32
        assert res.height >= 1


def test_t1_f4_render_config_dict_roundtrip() -> None:
    cfg = RenderConfig(
        width=48,
        character_set="ultra_sharp",
        render_mode="directional",
        artistic_style="cyberpunk",
        color_mode="palette",
        color_palette="neon",
        dither=True,
        invert=True,
        brightness=0.1,
        contrast=1.25,
        gamma=1.3,
        aspect_ratio=0.5,
        smooth_palette=False,
    )
    payload = json.loads(json.dumps(cfg.to_dict()))
    payload["unknown_extra_field"] = "ignored"
    restored = RenderConfig.from_dict(payload)
    assert restored == cfg


def test_t1_f4_custom_charset_resolution() -> None:
    img = make_gradient_rgb(64, 48)
    custom = " .oO@"
    cfg = RenderConfig(
        width=32,
        render_mode="ascii",
        character_set="custom",
        custom_chars=custom,
        crop_to_face=False,
    )
    res = render_image(img, cfg)
    assert set("".join(res.lines)).issubset(set(custom))


def test_t1_f4_style_determinism() -> None:
    img = make_shapes_rgb(64, 48)
    for style in ("minimalist", *R2_REQUIRED_STYLES):
        a = apply_artistic_style(img, style)
        b = apply_artistic_style(img, style)
        assert np.array_equal(a, b)


# ---------------------------------------------------------------------------
# F5: Color Modes & Palettes (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f5_monochrome_none_color_mode() -> None:
    img = make_shapes_rgb(64, 48)
    res = render_image(img, RenderConfig(width=32, color_mode="none", crop_to_face=False))
    assert res.fg_rgb is None
    assert res.bg_rgb is None
    ansi = export_ansi(res)
    assert "\x1b[38;2;" not in ansi


def test_t1_f5_true_color_preserves_channel_dominance() -> None:
    img = np.zeros((48, 80, 3), dtype=np.uint8)
    img[:, :40] = (230, 20, 20)
    img[:, 40:] = (20, 20, 230)
    res = render_image(
        img,
        RenderConfig(
            width=40,
            render_mode="ascii",
            color_mode="true_color",
            crop_to_face=False,
        ),
    )
    assert res.fg_rgb is not None
    assert res.fg_rgb.shape == (res.height, res.width, 3)
    assert res.fg_rgb.dtype == np.uint8
    left_mean = res.fg_rgb[:, :10].mean(axis=(0, 1))
    right_mean = res.fg_rgb[:, -10:].mean(axis=(0, 1))
    assert left_mean[0] > left_mean[2] + 50
    assert right_mean[2] > right_mean[0] + 50


def test_t1_f5_all_seven_palettes_distinct() -> None:
    for required in ("grayscale", "rainbow", "fire", "ocean", "forest", "sunset", "neon"):
        assert required in COLOR_PALETTES
    img = make_gradient_rgb(80, 48)
    rendered = {}
    for pal in COLOR_PALETTES:
        res = render_image(
            img,
            RenderConfig(
                width=32,
                color_mode="palette",
                color_palette=pal,
                crop_to_face=False,
            ),
        )
        assert res.fg_rgb is not None
        assert res.fg_rgb.shape == (res.height, res.width, 3)
        rendered[pal] = res.fg_rgb

    names = list(rendered)
    for i, p1 in enumerate(names):
        for p2 in names[i + 1 :]:
            assert not np.array_equal(rendered[p1], rendered[p2])


def test_t1_f5_palette_density_and_hard_palette() -> None:
    img = make_gradient_rgb(80, 48)
    stops = COLOR_PALETTES["fire"]
    hard_res = render_image(
        img,
        RenderConfig(
            width=36,
            color_mode="palette_density",
            color_palette="fire",
            smooth_palette=False,
            crop_to_face=False,
        ),
    )
    assert hard_res.fg_rgb is not None
    unique_colors = {tuple(int(c) for c in px) for px in hard_res.fg_rgb.reshape(-1, 3)}
    assert unique_colors.issubset(set(stops))
    assert len(unique_colors) <= len(stops)


def test_t1_f5_ansi_color_and_grayscale_parity() -> None:
    img = make_gradient_rgb(64, 48)
    for color_mode in ("true_color", "palette"):
        res = render_image(
            img,
            RenderConfig(
                width=24,
                color_mode=color_mode,
                color_palette="grayscale",
                crop_to_face=False,
            ),
        )
        ansi = export_ansi(res)
        assert "\x1b[38;2;" in ansi
        lines = ansi.splitlines()
        assert len(lines) == res.height
        assert all(line.endswith("\x1b[0m") for line in lines)
