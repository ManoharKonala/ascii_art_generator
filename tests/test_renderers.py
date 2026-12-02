import numpy as np
import pytest

from ascii_studio.config import COLOR_MODES, PRESETS, RENDER_MODES, RenderConfig
from ascii_studio.pipeline import make_sample_image
from ascii_studio.renderers import render_image


def _make_gradient_rgb(width: int = 160, height: int = 120) -> np.ndarray:
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    r = np.tile(x, (height, 1))
    g = np.tile(y[:, None], (1, width))
    b = np.full((height, width), 120, dtype=np.uint8)
    return np.stack([r, g, b], axis=-1)


def test_standard_ascii_render_dimensions_and_determinism():
    img = _make_gradient_rgb()
    cfg = RenderConfig(width=60, render_mode="ascii", crop_to_face=False)
    res1 = render_image(img, cfg)
    res2 = render_image(img, cfg)

    assert res1.width == 60
    assert res1.height > 10
    assert res1.text == res2.text
    assert res1.fg_rgb is None


def test_directional_edges_emit_orientation_glyphs():
    # Crisp bright square on dark background produces vertical and horizontal edges
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    img[30:90, 30:90] = 255
    cfg = RenderConfig(
        width=60,
        render_mode="directional",
        clahe_clip_limit=1.0,
        bilateral_d=0,
        unsharp_strength=0.0,
        crop_to_face=False,
        directional_threshold=0.25,
    )
    res = render_image(img, cfg)
    text = res.text
    assert "|" in text
    assert "-" in text


def test_half_block_true_color_populates_fg_and_bg():
    img = _make_gradient_rgb()
    cfg = RenderConfig(
        width=50,
        render_mode="half_block",
        color_mode="true_color",
        crop_to_face=False,
    )
    res = render_image(img, cfg)
    assert res.width == 50
    assert res.fg_rgb is not None
    assert res.bg_rgb is not None
    assert res.fg_rgb.shape == (res.height, res.width, 3)
    assert res.bg_rgb.shape == (res.height, res.width, 3)
    assert set("".join(res.lines)) == {"▀"}


def test_half_block_monochrome_uses_block_glyphs():
    img = _make_gradient_rgb()
    cfg = RenderConfig(
        width=40,
        render_mode="half_block",
        color_mode="none",
        dither=True,
        crop_to_face=False,
    )
    res = render_image(img, cfg)
    assert res.fg_rgb is None
    assert set("".join(res.lines)).issubset({" ", "▀", "▄", "█"})


def test_braille_mode_produces_unicode_braille_range():
    img = _make_gradient_rgb()
    cfg = RenderConfig(
        width=40,
        render_mode="braille",
        color_mode="palette",
        color_palette="neon",
        dither=True,
        crop_to_face=False,
    )
    res = render_image(img, cfg)
    assert res.width == 40
    assert res.fg_rgb is not None
    for ch in "".join(res.lines):
        assert 0x2800 <= ord(ch) <= 0x28FF


def test_all_presets_render_without_error():
    img = _make_gradient_rgb(100, 80)
    for name in PRESETS:
        cfg = RenderConfig.from_preset(name, width=40)
        res = render_image(img, cfg)
        assert res.width == 40
        assert res.height > 0


def test_half_block_true_color_honors_tone_invert_and_dither():
    # Include pure black + saturated coral/blue + gradient to verify luminance transfer
    img = _make_gradient_rgb(120, 90)
    img[:20, :20] = (0, 0, 0)
    img[20:40, 20:40] = (0, 0, 255)

    base = render_image(
        img,
        RenderConfig(
            width=40,
            render_mode="half_block",
            color_mode="true_color",
            crop_to_face=False,
        ),
    )
    bright = render_image(
        img,
        RenderConfig(
            width=40,
            render_mode="half_block",
            color_mode="true_color",
            brightness=0.35,
            crop_to_face=False,
        ),
    )
    contrast_cfg = render_image(
        img,
        RenderConfig(
            width=40,
            render_mode="half_block",
            color_mode="true_color",
            contrast=1.8,
            crop_to_face=False,
        ),
    )
    gamma_cfg = render_image(
        img,
        RenderConfig(
            width=40,
            render_mode="half_block",
            color_mode="true_color",
            gamma=0.5,
            crop_to_face=False,
        ),
    )
    inverted = render_image(
        img,
        RenderConfig(
            width=40,
            render_mode="half_block",
            color_mode="true_color",
            invert=True,
            crop_to_face=False,
        ),
    )
    dithered = render_image(
        img,
        RenderConfig(
            width=40,
            render_mode="half_block",
            color_mode="true_color",
            dither=True,
            crop_to_face=False,
        ),
    )

    for variant in (bright, contrast_cfg, gamma_cfg, inverted, dithered):
        assert not np.array_equal(base.fg_rgb, variant.fg_rgb)
        assert not np.array_equal(base.bg_rgb, variant.bg_rgb)

    # Pure black top-left lifts under invert=True
    assert int(inverted.fg_rgb[0, 0].mean()) > 200
    assert int(base.fg_rgb[0, 0].mean()) < 20


def test_palette_color_mode_honors_tone_invert_and_dither():
    img = _make_gradient_rgb(120, 90)
    for mode in ("ascii", "half_block"):
        for smooth in (False, True):
            base = render_image(
                img,
                RenderConfig(
                    width=36,
                    render_mode=mode,
                    color_mode="palette",
                    color_palette="fire",
                    smooth_palette=smooth,
                    crop_to_face=False,
                ),
            )
            inv = render_image(
                img,
                RenderConfig(
                    width=36,
                    render_mode=mode,
                    color_mode="palette",
                    color_palette="fire",
                    smooth_palette=smooth,
                    invert=True,
                    crop_to_face=False,
                ),
            )
            dith = render_image(
                img,
                RenderConfig(
                    width=36,
                    render_mode=mode,
                    color_mode="palette",
                    color_palette="fire",
                    smooth_palette=smooth,
                    dither=True,
                    crop_to_face=False,
                ),
            )
            assert not np.array_equal(base.fg_rgb, inv.fg_rgb)
            assert not np.array_equal(base.fg_rgb, dith.fg_rgb)
            if mode == "half_block":
                assert not np.array_equal(base.bg_rgb, inv.bg_rgb)


def test_directional_grid_preserves_rectangular_width():
    img = np.zeros((80, 80, 3), dtype=np.uint8)
    img[20:60, 20:60] = 255
    cfg = RenderConfig(
        width=45,
        render_mode="directional",
        directional_threshold=0.0,
        crop_to_face=False,
    )
    res = render_image(img, cfg)
    assert res.height > 0
    assert all(len(line) == 45 for line in res.lines)


def test_quadrant_monochrome_and_step_edge_cases():
    quad_glyphs = set(" ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█")
    black = np.zeros((40, 80, 3), dtype=np.uint8)
    white = np.full((40, 80, 3), 255, dtype=np.uint8)

    res_black = render_image(
        black,
        RenderConfig(
            width=20,
            render_mode="quadrant",
            color_mode="none",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            crop_to_face=False,
        ),
    )
    assert res_black.fg_rgb is None and res_black.bg_rgb is None
    assert set("".join(res_black.lines)) == {" "}

    res_white = render_image(
        white,
        RenderConfig(
            width=20,
            render_mode="quadrant",
            color_mode="none",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            crop_to_face=False,
        ),
    )
    assert set("".join(res_white.lines)) == {"█"}

    grad = _make_gradient_rgb(120, 90)
    res_grad = render_image(
        grad,
        RenderConfig(
            width=40,
            render_mode="quadrant",
            color_mode="none",
            dither=True,
            crop_to_face=False,
        ),
    )
    chars = set("".join(res_grad.lines))
    assert chars.issubset(quad_glyphs)
    assert len(chars) > 4

    # Horizontal step edge emits half/quadrant boundary glyphs cleanly
    step = np.zeros((80, 80, 3), dtype=np.uint8)
    step[40:, :] = 255
    res_step = render_image(
        step,
        RenderConfig(
            width=24,
            render_mode="quadrant",
            color_mode="none",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            crop_to_face=False,
        ),
    )
    assert "█" in res_step.text and " " in res_step.text


def test_quadrant_colored_modes_flat_cells_and_toned_gray_consistency():
    quad_glyphs = set(" ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█")
    # Flat black & flat white guard
    for val, expected_ch in ((0, " "), (255, "█")):
        solid = np.full((32, 64, 3), val, dtype=np.uint8)
        res = render_image(
            solid,
            RenderConfig(
                width=20,
                render_mode="quadrant",
                color_mode="true_color",
                clahe_clip_limit=1.0,
                bilateral_d=0,
                unsharp_strength=0.0,
                crop_to_face=False,
            ),
        )
        assert set("".join(res.lines)) == {expected_ch}
        assert res.fg_rgb is not None and res.bg_rgb is not None
        assert res.fg_rgb.shape == (res.height, res.width, 3)
        assert res.bg_rgb.shape == (res.height, res.width, 3)
        assert res.fg_rgb.dtype == np.uint8 and res.bg_rgb.dtype == np.uint8

    # Toned gray consistency (brightness, contrast, gamma, invert, dither)
    img = _make_gradient_rgb(120, 90)
    img[:20, :20] = (0, 0, 0)
    base = render_image(
        img,
        RenderConfig(width=32, render_mode="quadrant", color_mode="true_color", crop_to_face=False),
    )
    assert set("".join(base.lines)).issubset(quad_glyphs)
    for kw in (
        {"brightness": 0.35},
        {"contrast": 1.8},
        {"gamma": 0.5},
        {"invert": True},
        {"dither": True},
    ):
        var = render_image(
            img,
            RenderConfig(
                width=32,
                render_mode="quadrant",
                color_mode="true_color",
                crop_to_face=False,
                **kw,
            ),
        )
        assert not np.array_equal(base.fg_rgb, var.fg_rgb)
        assert not np.array_equal(base.bg_rgb, var.bg_rgb)


def test_box_edge_structure_diagonals_flat_and_dither():
    box_glyphs = set(" ·╵╶└╷│┌├╴┘─┴┐┤┬┼╱╲╳")
    # Crisp bright square on dark background emits connected box-drawing lines & corners
    square = np.zeros((120, 120, 3), dtype=np.uint8)
    square[30:90, 30:90] = 255
    res_sq = render_image(
        square,
        RenderConfig(
            width=40,
            render_mode="box_edge",
            color_mode="none",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            directional_threshold=0.25,
            crop_to_face=False,
        ),
    )
    chars = set("".join(res_sq.lines))
    assert chars.issubset(box_glyphs)
    assert "─" in chars
    assert "│" in chars
    assert any(c in chars for c in ("┌", "┐", "└", "┘"))
    assert all(len(line) == res_sq.width for line in res_sq.lines)

    # Diagonal line
    diag = np.zeros((120, 120, 3), dtype=np.uint8)
    for i in range(15, 105):
        diag[i, i - 1 : i + 2] = 255
    res_diag = render_image(
        diag,
        RenderConfig(
            width=40,
            render_mode="box_edge",
            color_mode="none",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            directional_threshold=0.25,
            crop_to_face=False,
        ),
    )
    diag_chars = set("".join(res_diag.lines))
    assert diag_chars.issubset(box_glyphs)
    assert len(diag_chars - {" "}) > 0

    # Flat image should produce empty spaces without error
    flat = np.full((60, 60, 3), 128, dtype=np.uint8)
    res_flat = render_image(
        flat,
        RenderConfig(
            width=24,
            render_mode="box_edge",
            color_mode="none",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            crop_to_face=False,
        ),
    )
    assert set("".join(res_flat.lines)) == {" "}

    # Dither adds background stippling on bright regions
    res_dith = render_image(
        square,
        RenderConfig(
            width=40,
            render_mode="box_edge",
            color_mode="none",
            dither=True,
            crop_to_face=False,
        ),
    )
    assert "·" in res_dith.text


def test_halftone_glyphs_bayer_vs_floyd_steinberg_and_tone():
    dot_glyphs = {" ", ".", "·", "•", "●"}
    grad = _make_gradient_rgb(120, 90)
    bayer = render_image(
        grad,
        RenderConfig(
            width=40,
            render_mode="halftone",
            color_mode="none",
            dither=False,
            crop_to_face=False,
        ),
    )
    fs = render_image(
        grad,
        RenderConfig(
            width=40,
            render_mode="halftone",
            color_mode="none",
            dither=True,
            crop_to_face=False,
        ),
    )
    assert set("".join(bayer.lines)).issubset(dot_glyphs)
    assert set("".join(fs.lines)).issubset(dot_glyphs)
    assert bayer.text != fs.text

    black = np.zeros((32, 64, 3), dtype=np.uint8)
    white = np.full((32, 64, 3), 255, dtype=np.uint8)
    res_b = render_image(
        black,
        RenderConfig(
            width=20,
            render_mode="halftone",
            color_mode="none",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            crop_to_face=False,
        ),
    )
    res_w = render_image(
        white,
        RenderConfig(
            width=20,
            render_mode="halftone",
            color_mode="none",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            crop_to_face=False,
        ),
    )
    res_b_inv = render_image(
        black,
        RenderConfig(
            width=20,
            render_mode="halftone",
            color_mode="none",
            clahe_clip_limit=1.0,
            bilateral_d=0,
            unsharp_strength=0.0,
            invert=True,
            crop_to_face=False,
        ),
    )
    assert set("".join(res_b.lines)) == {" "}
    assert set("".join(res_w.lines)) == {"●"}
    assert set("".join(res_b_inv.lines)) == {"●"}


@pytest.mark.parametrize("mode", RENDER_MODES)
@pytest.mark.parametrize("color_mode", COLOR_MODES)
def test_render_modes_x_color_modes_matrix(mode, color_mode):
    img = make_sample_image("geometric", width=160, height=120)
    cfg = RenderConfig(
        width=32,
        render_mode=mode,
        color_mode=color_mode,
        color_palette="neon",
        crop_to_face=False,
    )
    res = render_image(img, cfg)
    assert res.mode == mode
    assert res.width == 32
    assert res.height > 0
    assert all(len(line) == 32 for line in res.lines)

    if mode in ("mosaic", "lego", "pixel"):
        # colour is the whole point of these modes: "none" renders grey tiles, not blank ones
        assert res.fg_rgb is not None and res.bg_rgb is not None
        assert res.fg_rgb.shape == res.bg_rgb.shape == (res.height, 32, 3)
    elif mode == "dither":
        has_paper = color_mode in ("palette", "palette_density")
        assert (res.fg_rgb is None) == (color_mode == "none")
        assert (res.bg_rgb is not None) == has_paper
    elif color_mode == "none":
        assert res.fg_rgb is None
        assert res.bg_rgb is None
    else:
        assert res.fg_rgb is not None
        assert res.fg_rgb.shape == (res.height, 32, 3)
        assert res.fg_rgb.dtype == np.uint8
        if mode in ("half_block", "quadrant"):
            assert res.bg_rgb is not None
            assert res.bg_rgb.shape == (res.height, 32, 3)
            assert res.bg_rgb.dtype == np.uint8
        else:
            assert res.bg_rgb is None


def test_all_presets_render_across_sample_images():
    for sample_name in ("portrait_demo", "geometric"):
        img = make_sample_image(sample_name, width=160, height=120)
        for preset_name in PRESETS:
            cfg = RenderConfig.from_preset(preset_name, width=36)
            res = render_image(img, cfg)
            assert res.width == 36
            assert res.height > 0
            assert all(len(line) == 36 for line in res.lines)


@pytest.mark.parametrize("mode", ["mosaic", "lego", "pixel"])
@pytest.mark.parametrize("color_mode", ["none", "true_color", "palette"])
def test_colour_intrinsic_modes_always_emit_cell_colours(mode, color_mode):
    img = make_sample_image("portrait_demo", width=160, height=120)
    r = render_image(img, RenderConfig(render_mode=mode, width=40, color_mode=color_mode))
    assert r.width == 40 and r.height > 0
    assert r.fg_rgb is not None and r.bg_rgb is not None
    assert r.fg_rgb.shape == r.bg_rgb.shape == (r.height, r.width, 3)
    # "none" falls back to grey tones rather than a wall of identical white tiles
    assert len(np.unique(r.fg_rgb.reshape(-1, 3), axis=0)) > 2


def test_lego_and_pixel_posterise_colours():
    img = make_sample_image("portrait_demo", width=160, height=120)
    for mode in ("lego", "pixel"):
        r = render_image(img, RenderConfig(render_mode=mode, width=50, color_mode="true_color"))
        levels = np.unique(r.bg_rgb)
        assert len(levels) <= 5, mode


@pytest.mark.parametrize("dither", [False, True])
def test_dither_mode_is_one_bit_half_blocks(dither):
    img = make_sample_image("portrait_demo", width=160, height=120)
    r = render_image(img, RenderConfig(render_mode="dither", width=48, dither=dither))
    assert set("".join(r.lines)) <= set(" ▄▀█")
    cfg = RenderConfig(
        render_mode="dither", width=48, color_mode="palette", color_palette="gameboy"
    )
    pal = render_image(img, cfg)
    # palette mode paints the "paper" with the palette's darkest stop
    assert pal.bg_rgb is not None and np.all(pal.bg_rgb == np.array([15, 56, 15]))


@pytest.mark.parametrize(
    "mode,glyphs",
    [
        ("cross", " ·+×╳"),
        ("diamond", " ·◇◈◆"),
        ("lines", " ┊╎│┃▌█"),
        ("diagonal", " ·/╱◢█"),
    ],
)
def test_ramp_modes_use_their_glyph_ramp_and_grow_with_brightness(mode, glyphs):
    dark = np.full((80, 80, 3), 10, dtype=np.uint8)
    bright = np.full((80, 80, 3), 245, dtype=np.uint8)
    cfg = RenderConfig(render_mode=mode, width=20, clahe_clip_limit=0.0)
    r_dark, r_bright = render_image(dark, cfg), render_image(bright, cfg)
    for r in (r_dark, r_bright):
        assert set("".join(r.lines)) <= set(glyphs)
    rank = {g: i for i, g in enumerate(glyphs)}
    mean = lambda r: np.mean([rank[c] for c in "".join(r.lines)])  # noqa: E731
    assert mean(r_bright) > mean(r_dark)


def test_mixed_mode_blends_dots_and_characters():
    img = make_sample_image("portrait_demo", width=200, height=150)
    r = render_image(img, RenderConfig(render_mode="mixed", width=80))
    chars = set("".join(r.lines))
    assert chars & set("·•●")  # flat areas become dots
    assert chars - set(" .·•●")  # textured areas keep the character ramp
    assert all(len(line) == r.width for line in r.lines)
