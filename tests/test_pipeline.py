import numpy as np
import pytest
from PIL import Image

import ascii_studio
from ascii_studio.config import (
    ARTISTIC_STYLES,
    CHARACTER_SETS,
    PRESETS,
    RENDER_MODES,
    RenderConfig,
)
from ascii_studio.pipeline import (
    adjust_tone,
    apply_artistic_style,
    compute_sobel_gradients,
    floyd_steinberg_dither,
    load_image_rgb,
    make_sample_image,
    map_palette_colors,
    ordered_bayer_dither,
    perceptual_luminance,
)


def test_vintage_sepia_preserves_warm_red_over_blue():
    # Regression test: old OpenCV BGR matrix swapped R and B channels on RGB input.
    neutral = np.full((16, 16, 3), 160, dtype=np.uint8)
    vintage = apply_artistic_style(neutral, "vintage")
    assert vintage.dtype == np.uint8
    # True sepia on neutral gray must have R > G > B
    assert int(vintage[0, 0, 0]) > int(vintage[0, 0, 1]) > int(vintage[0, 0, 2])


def test_exif_transpose_applied_on_load(tmp_path):
    # Create a 40x20 landscape image tagged with EXIF Orientation=6 (90 deg CW -> 20x40 portrait)
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = img.getexif()
    exif[0x0112] = 6
    path = tmp_path / "rotated.jpg"
    img.save(path, exif=exif)

    loaded = load_image_rgb(path)
    assert loaded.shape[:2] == (40, 20)


def test_bt709_luminance_weights():
    green = np.zeros((2, 2, 3), dtype=np.uint8)
    green[:, :, 1] = 255
    red = np.zeros((2, 2, 3), dtype=np.uint8)
    red[:, :, 0] = 255
    blue = np.zeros((2, 2, 3), dtype=np.uint8)
    blue[:, :, 2] = 255

    assert perceptual_luminance(green)[0, 0] > perceptual_luminance(red)[0, 0]
    assert perceptual_luminance(red)[0, 0] > perceptual_luminance(blue)[0, 0]


def test_adjust_tone_invert():
    ramp = np.array([[0, 255]], dtype=np.uint8)
    inv = adjust_tone(ramp, invert=True)
    assert inv[0, 0] == 255
    assert inv[0, 1] == 0


def test_floyd_steinberg_dither_produces_valid_levels():
    grad = np.tile(np.linspace(0.0, 1.0, 32, dtype=np.float32), (16, 1))
    dithered = floyd_steinberg_dither(grad, levels=4)
    assert dithered.shape == grad.shape
    assert float(dithered.min()) >= 0.0
    assert float(dithered.max()) <= 1.0
    # Mean brightness should be closely preserved
    assert abs(float(dithered.mean()) - float(grad.mean())) < 0.05


def test_sobel_gradients_vertical_and_horizontal_edges():
    vert_img = np.zeros((32, 32), dtype=np.uint8)
    vert_img[:, 16:] = 255
    mag, angle = compute_sobel_gradients(vert_img)
    assert mag[16, 16] > 0.5
    # Vertical edge has horizontal gradient -> angle near 0 degrees
    assert abs(np.degrees(angle[16, 16])) < 5.0


def test_smooth_palette_interpolation():
    lum = np.array([[0, 128, 255]], dtype=np.uint8)
    rgb = map_palette_colors(lum, "fire", smooth=True)
    assert rgb.shape == (1, 3, 3)
    assert tuple(rgb[0, 0]) == (30, 0, 0)
    assert tuple(rgb[0, 2]) == (255, 255, 255)


def test_render_config_custom_charset_fallback():
    cfg = RenderConfig(character_set="custom", custom_chars="")
    assert len(cfg.resolve_charset()) > 10
    cfg_custom = RenderConfig(character_set="custom", custom_chars=" .#")
    assert cfg_custom.resolve_charset() == " .#"


def test_minimalist_handles_tiny_and_1px_images_deterministically():
    for shape in ((1, 1, 3), (2, 2, 3), (1, 10, 3), (32, 32, 3)):
        rng = np.random.default_rng(42)
        img = rng.integers(0, 256, size=shape, dtype=np.uint8)
        out1 = apply_artistic_style(img, "minimalist")
        out2 = apply_artistic_style(img, "minimalist")
        assert out1.shape == shape
        assert out1.dtype == np.uint8
        assert np.array_equal(out1, out2)


def test_abstract_handles_1px_dimensions():
    for shape in ((1, 16, 3), (16, 1, 3), (1, 1, 3)):
        img = np.full(shape, 180, dtype=np.uint8)
        out = apply_artistic_style(img, "abstract")
        assert out.shape == shape
        assert out.dtype == np.uint8


def test_load_image_rgb_single_channel_and_alpha_modes(tmp_path):
    gray_1ch = np.full((16, 16, 1), 140, dtype=np.uint8)
    loaded_1ch = load_image_rgb(gray_1ch)
    assert loaded_1ch.shape == (16, 16, 3)
    assert np.all(loaded_1ch == 140)

    rgba_zero = np.full((16, 16, 4), 200, dtype=np.uint8)
    rgba_zero[:, :, 3] = 0
    loaded_rgba = load_image_rgb(rgba_zero)
    assert loaded_rgba.shape == (16, 16, 3)
    assert np.all(loaded_rgba == 0)

    la_img = Image.new("LA", (16, 16), (128, 0))
    assert np.all(load_image_rgb(la_img) == 0)

    pa_img = Image.new("PA", (16, 16), (10, 0))
    assert np.all(load_image_rgb(pa_img) == 0)

    p_img = Image.new("P", (16, 16), 0)
    p_img.putpalette([255, 0, 0] + [0, 0, 0] * 255)
    p_img.info["transparency"] = 0
    assert np.all(load_image_rgb(p_img) == 0)

    file_path = tmp_path / "temp_close_check.png"
    Image.new("RGB", (12, 12), (20, 40, 60)).save(file_path)
    arr = load_image_rgb(file_path)
    assert arr.shape == (12, 12, 3)
    # File handle must be closed so immediate unlink succeeds on Windows
    file_path.unlink()
    assert not file_path.exists()


def test_render_config_validation_and_from_dict():
    bad_kwargs = [
        {"contrast": 0.0},
        {"contrast": -1.0},
        {"bilateral_d": -1},
        {"unsharp_strength": -0.1},
        {"directional_threshold": -0.1},
        {"directional_threshold": 1.1},
        {"gamma": float("nan")},
        {"width": True},
        {"custom_chars": 123},
    ]
    for kw in bad_kwargs:
        with pytest.raises(ValueError):
            RenderConfig(**kw)

    with pytest.raises(ValueError):
        RenderConfig.from_dict(["not", "a", "mapping"])  # type: ignore[arg-type]

    cfg = RenderConfig.from_dict({"width": 80, "unknown_key": 999, "custom_chars": None})
    assert cfg.width == 80
    assert cfg.custom_chars == ""


def test_make_sample_image_deterministic_and_exported():
    for name in ("portrait_demo", "gradient_grid", "geometric"):
        img1 = ascii_studio.make_sample_image(name, width=160, height=120)
        img2 = ascii_studio.make_sample_image(name, width=160, height=120)
        assert img1.shape == (120, 160, 3)
        assert img1.dtype == np.uint8
        assert np.array_equal(img1, img2)
        assert float(img1.std()) > 10.0

    with pytest.raises(ValueError):
        ascii_studio.make_sample_image("nonexistent")
    with pytest.raises(ValueError):
        ascii_studio.make_sample_image("portrait_demo", width=0, height=10)


def test_m2_config_registries_and_new_presets():
    assert len(RENDER_MODES) == 11
    for mode in ("quadrant", "box_edge", "halftone"):
        assert mode in RENDER_MODES

    assert len(ARTISTIC_STYLES) == 13
    for style in ("woodcut", "synthwave", "watercolor", "noir", "thermal"):
        assert style in ARTISTIC_STYLES

    assert CHARACTER_SETS["halftone_dots"] == "●•·. "
    assert len(PRESETS) == 20
    for preset_name in (
        "quadrant_hd",
        "blueprint_box",
        "woodcut_print",
        "synthwave_glow",
        "halftone_noir",
    ):
        assert preset_name in PRESETS
        cfg = RenderConfig.from_preset(preset_name)
        assert cfg.render_mode in RENDER_MODES
        assert cfg.artistic_style in ARTISTIC_STYLES


def test_all_artistic_styles_shape_dtype_determinism_and_tiny_edges():
    rng = np.random.default_rng(123)
    shapes = ((1, 1, 3), (2, 2, 3), (1, 17, 3), (17, 1, 3), (33, 47, 3))
    for style in ARTISTIC_STYLES:
        for shape in shapes:
            for sample in (
                np.zeros(shape, dtype=np.uint8),
                np.full(shape, 255, dtype=np.uint8),
                rng.integers(0, 256, size=shape, dtype=np.uint8),
            ):
                out1 = apply_artistic_style(sample, style)
                out2 = apply_artistic_style(sample, style)
                assert out1.shape == shape
                assert out1.dtype == np.uint8
                assert out1.flags["C_CONTIGUOUS"]
                assert np.array_equal(out1, out2)


def test_apply_artistic_style_normalizes_2d_1ch_4ch_non_contiguous_and_empty():
    base = make_sample_image("geometric", width=32, height=24)
    non_contig = base[::2, ::2]
    assert not non_contig.flags["C_CONTIGUOUS"]
    gray_2d = perceptual_luminance(base)
    gray_1ch = gray_2d[:, :, None]
    rgba_4ch = np.dstack([base, np.full((24, 32), 200, dtype=np.uint8)])
    empty = np.zeros((0, 0, 3), dtype=np.uint8)

    for style in ARTISTIC_STYLES:
        out_nc = apply_artistic_style(non_contig, style)
        assert out_nc.shape == non_contig.shape
        assert out_nc.dtype == np.uint8
        assert out_nc.flags["C_CONTIGUOUS"]

        out_2d = apply_artistic_style(gray_2d, style)
        assert out_2d.shape == (24, 32, 3)
        assert out_2d.dtype == np.uint8

        out_1ch = apply_artistic_style(gray_1ch, style)
        assert out_1ch.shape == (24, 32, 3)
        assert out_1ch.dtype == np.uint8

        out_4ch = apply_artistic_style(rgba_4ch, style)
        assert out_4ch.shape == (24, 32, 3)
        assert out_4ch.dtype == np.uint8

        out_empty = apply_artistic_style(empty, style)
        assert out_empty.shape == (0, 0, 3)
        assert out_empty.dtype == np.uint8


def test_new_styles_distinct_from_photorealistic_and_each_other():
    src = make_sample_image("portrait_demo", width=240, height=180)
    photo = apply_artistic_style(src, "photorealistic").astype(np.float32)
    painting = apply_artistic_style(src, "painting").astype(np.float32)

    new_styles = ("woodcut", "synthwave", "watercolor", "noir", "thermal")
    outputs = {s: apply_artistic_style(src, s).astype(np.float32) for s in new_styles}

    for style, arr in outputs.items():
        mae_photo = float(np.mean(np.abs(arr - photo)))
        assert mae_photo > 8.0, f"{style} too close to photorealistic (MAE={mae_photo})"

    assert float(np.mean(np.abs(outputs["watercolor"] - painting))) > 8.0

    for i, s1 in enumerate(new_styles):
        for s2 in new_styles[i + 1 :]:
            mae = float(np.mean(np.abs(outputs[s1] - outputs[s2])))
            assert mae > 8.0, f"{s1} and {s2} too similar (MAE={mae})"


def test_new_styles_domain_signatures():
    # High-contrast block for edge/band signatures
    block = np.zeros((64, 64, 3), dtype=np.uint8)
    block[16:48, 16:48] = 220

    wood = apply_artistic_style(block, "woodcut")
    # Dark woodcut ink contours along the square border
    assert int(wood[16, 32].mean()) < 60
    assert int(wood[32, 32].mean()) > 180

    # Synthwave: vivid non-grayscale chroma and scanline row modulation
    grad = make_sample_image("gradient_grid", width=64, height=64)
    synth = apply_artistic_style(grad, "synthwave")
    assert float(np.std(synth.astype(np.float32), axis=2).mean()) > 15.0
    assert float(synth[0::2].mean()) > float(synth[1::2].mean())

    # Watercolor: edge darkening on step boundary + smooth interior
    wc = apply_artistic_style(block, "watercolor")
    assert int(wc[16, 32].mean()) < int(wc[32, 32].mean())

    # Noir: cool silver-gelatin tint and darker corners than center (vignette)
    bright = np.full((64, 64, 3), 230, dtype=np.uint8)
    noir = apply_artistic_style(bright, "noir")
    center = noir[32, 32]
    corner = noir[0, 0]
    assert int(center[2]) >= int(center[1]) >= int(center[0])
    assert float(center.mean()) > float(corner.mean()) + 30.0

    # Thermal: bright/edge pixels shift toward warm red/amber compared to cool dark background
    therm = apply_artistic_style(block, "thermal")
    bg_px = therm[4, 4]
    fg_px = therm[32, 32]
    assert int(bg_px[2]) > int(bg_px[0])
    assert int(fg_px[0]) > int(fg_px[2])


def test_new_styles_large_1080p_output_integrity():
    img_1080 = make_sample_image("portrait_demo", width=640, height=360)
    big = np.repeat(np.repeat(img_1080, 3, axis=0), 3, axis=1)  # 1920x1080
    for style in ("woodcut", "synthwave", "watercolor", "noir", "thermal"):
        out = apply_artistic_style(big, style)
        assert out.shape == (1080, 1920, 3)
        assert out.dtype == np.uint8
        assert out.flags["C_CONTIGUOUS"]


def test_ordered_bayer_dither_levels_endpoints_shapes_and_midtone():
    for shape in ((1, 1), (3, 5), (16, 32)):
        zeros = np.zeros(shape, dtype=np.float32)
        ones = np.ones(shape, dtype=np.float32)
        for levels in (2, 4, 5):
            dz = ordered_bayer_dither(zeros, levels)
            do = ordered_bayer_dither(ones, levels)
            assert dz.shape == shape
            assert dz.dtype == np.float32
            assert np.all(dz == 0.0)
            assert np.all(do == 1.0)

    mid = np.full((16, 16), 0.5, dtype=np.float32)
    d2 = ordered_bayer_dither(mid, levels=2)
    assert float(d2.min()) == 0.0 and float(d2.max()) == 1.0
    assert abs(float(d2.mean()) - 0.5) < 1e-5

    d1 = ordered_bayer_dither(mid, levels=1)
    assert np.all(d1 == 0.0)

    empty = np.zeros((0, 0), dtype=np.float32)
    assert ordered_bayer_dither(empty, 4).shape == (0, 0)
