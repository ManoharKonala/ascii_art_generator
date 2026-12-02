"""Tier 3 E2E pairwise combinatorial and cross-frontend parity tests."""

from __future__ import annotations

import io
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tkinter import filedialog

import cv2
import numpy as np
import pytest
from PIL import Image

from ascii_studio.cli import main as cli_main
from ascii_studio.config import (
    ARTISTIC_STYLES,
    COLOR_MODES,
    COLOR_PALETTES,
    PRESETS,
    RENDER_MODES,
    RenderConfig,
)
from ascii_studio.exporters import export_html, export_image, export_text
from ascii_studio.gui import UltimateASCIIGUI
from ascii_studio.media import (
    export_ascii_gif,
    export_ascii_html_animation,
    export_ascii_video,
    render_media_frames,
)
from ascii_studio.renderers import render_image

from .conftest import (
    R2_REQUIRED_MODES,
    R2_REQUIRED_STYLES,
    REPO_ROOT,
    make_animated_gif,
    make_gradient_rgb,
    make_portrait_like_rgb,
    make_shapes_rgb,
    make_synthetic_video,
    pump_tk_until,
    save_rgb_png,
    tk_root,
)

pytestmark = pytest.mark.tier3


def test_t3_01_pairwise_render_modes_x_artistic_styles() -> None:
    assert len(RENDER_MODES) >= 6
    assert len(ARTISTIC_STYLES) >= 12
    img = make_portrait_like_rgb(64, 64)
    n_pairs = max(len(RENDER_MODES), len(ARTISTIC_STYLES))
    for i in range(n_pairs):
        mode = RENDER_MODES[i % len(RENDER_MODES)]
        style = ARTISTIC_STYLES[(i * 3 + i // len(RENDER_MODES)) % len(ARTISTIC_STYLES)]
        cfg = RenderConfig(
            width=24,
            render_mode=mode,
            artistic_style=style,
            color_mode="true_color",
            crop_to_face=False,
        )
        res = render_image(img, cfg)
        assert res.width == 24
        assert res.height >= 1
        assert all(len(line) == 24 for line in res.lines)
        assert res.elapsed_ms >= 0.0


def test_t3_02_all_render_modes_x_all_color_modes() -> None:
    assert len(RENDER_MODES) >= 6
    img = make_shapes_rgb(64, 48)
    for mode in RENDER_MODES:
        for color_mode in COLOR_MODES:
            res = render_image(
                img,
                RenderConfig(
                    width=24,
                    render_mode=mode,
                    color_mode=color_mode,
                    color_palette="neon",
                    crop_to_face=False,
                ),
            )
            assert res.width == 24 and res.height >= 1
            if mode in ("mosaic", "lego", "pixel"):
                # these modes are drawn with colour: "none" gives grey tiles rather than no colours
                assert res.fg_rgb is not None and res.bg_rgb is not None
                assert res.fg_rgb.shape == res.bg_rgb.shape == (res.height, res.width, 3)
            elif mode == "dither":
                assert (res.fg_rgb is None) == (color_mode == "none")
            elif color_mode == "none":
                assert res.fg_rgb is None and res.bg_rgb is None
            else:
                assert res.fg_rgb is not None
                assert res.fg_rgb.shape == (res.height, res.width, 3)
                assert res.fg_rgb.dtype == np.uint8
                if mode in ("half_block", "quadrant"):
                    assert res.bg_rgb is not None
                    assert res.bg_rgb.shape == (res.height, res.width, 3)


def test_t3_03_all_palettes_x_smooth_hard_x_palette_modes() -> None:
    assert "quadrant" in RENDER_MODES
    img = make_gradient_rgb(64, 48)
    for mode in ("ascii", "quadrant"):
        for color_mode in ("palette", "palette_density"):
            for smooth in (True, False):
                for pal_name, stops in COLOR_PALETTES.items():
                    res = render_image(
                        img,
                        RenderConfig(
                            width=20,
                            render_mode=mode,
                            color_mode=color_mode,
                            color_palette=pal_name,
                            smooth_palette=smooth,
                            crop_to_face=False,
                        ),
                    )
                    assert res.fg_rgb is not None
                    if not smooth and mode == "ascii":
                        unique = {tuple(int(c) for c in px) for px in res.fg_rgb.reshape(-1, 3)}
                        assert unique.issubset(set(stops))


def test_t3_04_new_modes_x_all_static_exporters(tmp_path: Path) -> None:
    from ascii_studio.exporters import export_static_bytes

    img = make_shapes_rgb(64, 48)
    for mode in R2_REQUIRED_MODES:
        assert mode in RENDER_MODES
        res = render_image(
            img,
            RenderConfig(width=24, render_mode=mode, color_mode="true_color", crop_to_face=False),
        )
        raster_sizes = set()
        for fmt in ("txt", "ansi", "html", "svg", "png", "jpg", "webp"):
            raw, mime = export_static_bytes(res, fmt)
            assert len(raw) > 0 and mime
            if fmt == "svg":
                assert ET.fromstring(raw.decode("utf-8")).tag.endswith("svg")
            elif fmt == "html":
                assert "<pre" in raw.decode("utf-8")
            elif fmt in ("png", "jpg", "webp"):
                with Image.open(io.BytesIO(raw)) as im:
                    raster_sizes.add(im.size)
        assert len(raster_sizes) == 1
        out_png = tmp_path / f"{mode}.png"
        export_image(res, out_png, font_size=10)
        assert out_png.exists()


def test_t3_05_new_styles_x_color_modes_html_png_export(tmp_path: Path) -> None:
    img = make_shapes_rgb(64, 48)
    for style in R2_REQUIRED_STYLES:
        assert style in ARTISTIC_STYLES
        for color_mode in ("none", "true_color", "palette"):
            res = render_image(
                img,
                RenderConfig(
                    width=24,
                    artistic_style=style,
                    color_mode=color_mode,
                    color_palette="sunset",
                    crop_to_face=False,
                ),
            )
            html_doc = export_html(res)
            assert '<pre id="art">' in html_doc
            png_path = tmp_path / f"{style}_{color_mode}.png"
            im = export_image(res, png_path, font_size=10)
            assert png_path.exists()
            assert np.asarray(im).std() > 0.0


def test_t3_06_modes_x_animated_exporters(tmp_path: Path) -> None:
    gif_path = make_animated_gif(tmp_path / "src.gif", n_frames=3, size=(48, 36))
    for mode in ("ascii", "half_block", "braille", *R2_REQUIRED_MODES):
        assert mode in RENDER_MODES
        cfg = RenderConfig(width=18, render_mode=mode, color_mode="true_color", crop_to_face=False)
        results, durs = render_media_frames(gif_path, config=cfg)
        assert len(results) == 3

        out_gif = export_ascii_gif(results, durs, tmp_path / f"{mode}.gif", font_size=8)
        with Image.open(out_gif) as im:
            assert getattr(im, "n_frames", 0) == 3

        out_mp4 = export_ascii_video(results, durs, tmp_path / f"{mode}.mp4", font_size=8)
        cap = cv2.VideoCapture(str(out_mp4))
        try:
            assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 1
        finally:
            cap.release()

        out_avi = export_ascii_video(results, durs, tmp_path / f"{mode}.avi", font_size=8)
        assert out_avi.exists() and out_avi.stat().st_size > 0

        out_html = export_ascii_html_animation(results, durs, tmp_path / f"{mode}.html")
        assert "1 / 3" in out_html


def test_t3_07_dither_x_tone_controls_x_modes() -> None:
    img = make_gradient_rgb(64, 48)
    for mode in ("ascii", "directional", "half_block", "braille", "quadrant", "halftone"):
        assert mode in RENDER_MODES
        base = render_image(
            img,
            RenderConfig(
                width=24, render_mode=mode, dither=False, invert=False, crop_to_face=False
            ),
        )
        dith_inv = render_image(
            img,
            RenderConfig(
                width=24, render_mode=mode, dither=True, invert=True, crop_to_face=False
            ),
        )
        assert base.width == dith_inv.width == 24
        assert base.text != dith_inv.text


def test_t3_08_api_vs_cli_parity_text_and_html(tmp_path: Path) -> None:
    src = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "parity.png")
    cfg = RenderConfig(
        width=28,
        render_mode="half_block",
        artistic_style="vintage",
        color_mode="palette",
        color_palette="fire",
        crop_to_face=False,
    )
    api_res = render_image(src, cfg)
    api_txt = export_text(api_res)
    api_html = export_html(api_res)

    cli_txt_path = tmp_path / "cli.txt"
    cli_html_path = tmp_path / "cli.html"
    common = [
        "--cli",
        "-i",
        str(src),
        "--width",
        "28",
        "--mode",
        "half_block",
        "--style",
        "vintage",
        "--color-mode",
        "palette",
        "--palette",
        "fire",
        "--no-face-crop",
    ]
    assert cli_main([*common, "-o", str(cli_txt_path)]) == 0
    assert cli_main([*common, "-o", str(cli_html_path)]) == 0

    assert cli_txt_path.read_text(encoding="utf-8") == api_txt
    cli_html = cli_html_path.read_text(encoding="utf-8")
    assert api_html.split('<pre id="art">', 1)[1] == cli_html.split('<pre id="art">', 1)[1]


def test_t3_09_api_vs_web_render_and_export_parity(
    e2e_web_client, tmp_path: Path
) -> None:
    from ascii_studio.exporters import export_static_bytes

    src = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "web_parity.png")
    cfg = RenderConfig(
        width=24,
        render_mode="ascii",
        artistic_style="photorealistic",
        color_mode="true_color",
        crop_to_face=False,
    )
    api_res = render_image(src, cfg)

    png_bytes = src.read_bytes()
    form_data = {
        "width": "24",
        "render_mode": "ascii",
        "artistic_style": "photorealistic",
        "color_mode": "true_color",
        "crop_to_face": "false",
    }
    web_render = e2e_web_client.post(
        "/api/render",
        files={"file": ("web_parity.png", png_bytes, "image/png")},
        data=form_data,
    )
    assert web_render.status_code == 200, web_render.text
    assert web_render.json()["text"] == api_res.text

    for fmt in ("txt", "svg", "png"):
        api_bytes, _ = export_static_bytes(api_res, fmt)
        web_exp = e2e_web_client.post(
            "/api/export",
            files={"file": ("web_parity.png", png_bytes, "image/png")},
            data={**form_data, "format": fmt},
        )
        assert web_exp.status_code == 200, web_exp.text
        if fmt == "txt":
            assert web_exp.content == api_bytes
        elif fmt == "svg":
            assert ET.fromstring(web_exp.text).tag.endswith("svg")
        else:
            with Image.open(io.BytesIO(web_exp.content)) as w_im, Image.open(
                io.BytesIO(api_bytes)
            ) as a_im:
                assert w_im.size == a_im.size


def test_t3_10_cli_vs_legacy_facade_parity(tmp_path: Path) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from art_generator import UltimateASCIIGenerator

    src = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "facade_parity.png")
    gen = UltimateASCIIGenerator()
    facade_txt, _ = gen.generate_ultimate_ascii(
        str(src),
        width=28,
        artistic_style="painting",
        color_palette="ocean",
        enable_color=True,
        crop_to_face=False,
    )

    cli_txt_path = tmp_path / "cli_facade.txt"
    rc = cli_main(
        [
            "--cli",
            "-i",
            str(src),
            "-o",
            str(cli_txt_path),
            "--width",
            "28",
            "--style",
            "painting",
            "--color-mode",
            "palette",
            "--palette",
            "ocean",
            "--no-face-crop",
        ]
    )
    assert rc == 0
    assert cli_txt_path.read_text(encoding="utf-8") == facade_txt


def test_t3_11_all_presets_x_primary_exporters() -> None:
    from ascii_studio.exporters import export_static_bytes

    img = make_shapes_rgb(64, 48)
    for preset_name in PRESETS:
        cfg = RenderConfig.from_preset(preset_name, width=22, crop_to_face=False)
        res = render_image(img, cfg)
        for fmt in ("txt", "ansi", "html", "svg", "png"):
            raw, mime = export_static_bytes(res, fmt)
            assert len(raw) > 0 and mime


def test_t3_12_custom_charsets_x_calibration_x_modes() -> None:
    img = make_gradient_rgb(64, 48)
    for charset in (" .oO@", "░▒▓█"):
        for auto_cal in (True, False):
            for s_curve in (True, False):
                for mode in ("ascii", "directional"):
                    cfg = RenderConfig(
                        width=24,
                        render_mode=mode,
                        character_set="custom",
                        custom_chars=charset,
                        auto_calibrate_font=auto_cal,
                        use_s_curve=s_curve,
                        crop_to_face=False,
                    )
                    res = render_image(img, cfg)
                    allowed = set(charset) | (
                        {"|", "-", "/", "\\"} if mode == "directional" else set()
                    )
                    assert set("".join(res.lines)).issubset(allowed)


def test_t3_13_batch_cli_mixed_media_static_and_animated(tmp_path: Path) -> None:
    in_dir = tmp_path / "mixed_media"
    in_dir.mkdir()
    save_rgb_png(make_shapes_rgb(48, 36), in_dir / "still.png")
    make_animated_gif(in_dir / "loop.gif", n_frames=3, size=(48, 36))
    make_synthetic_video(in_dir / "clip.mp4", n_frames=4, fps=15.0, size=(48, 36))

    auto_out = tmp_path / "auto_out"
    rc_auto = cli_main(
        [
            "--cli",
            "--batch",
            "-i",
            str(in_dir),
            "-o",
            str(auto_out),
            "--format",
            "auto",
            "--width",
            "18",
            "--max-frames",
            "3",
            "--no-face-crop",
        ]
    )
    assert rc_auto == 0
    assert (auto_out / "still.txt").exists()
    assert (auto_out / "loop.gif").exists()
    assert (auto_out / "clip.gif").exists()

    html_out = tmp_path / "html_out"
    rc_html = cli_main(
        [
            "--cli",
            "--batch",
            "-i",
            str(in_dir),
            "-o",
            str(html_out),
            "--format",
            "html",
            "--width",
            "18",
            "--max-frames",
            "3",
            "--no-face-crop",
        ]
    )
    assert rc_html == 0
    for stem in ("still", "loop", "clip"):
        assert (html_out / f"{stem}.html").exists()


def test_t3_14_config_portability_cli_gui_web(
    e2e_web_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "port.png")
    cfg_path = tmp_path / "shared_config.json"
    cli_txt = tmp_path / "cli_out.txt"

    rc = cli_main(
        [
            "--cli",
            "-i",
            str(src),
            "-o",
            str(cli_txt),
            "--width",
            "26",
            "--mode",
            "ascii",
            "--style",
            "sketch",
            "--color-mode",
            "palette",
            "--palette",
            "forest",
            "--no-face-crop",
            "--save-config",
            str(cfg_path),
        ]
    )
    assert rc == 0
    expected_text = cli_txt.read_text(encoding="utf-8")
    loaded_cfg = RenderConfig.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))

    # Apply via Tkinter GUI
    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        gui.current_path = src
        monkeypatch.setattr(filedialog, "askopenfilename", lambda **_kw: str(cfg_path))
        gui.load_json_preset()
        gui.schedule_render(immediate=True)
        assert pump_tk_until(root, lambda: gui.current_result is not None, timeout_sec=8.0)
        assert gui.current_result is not None
        assert gui.current_result.text == expected_text

    # Apply via Web API
    with src.open("rb") as fh:
        web_resp = e2e_web_client.post(
            "/api/render",
            files={"file": ("port.png", fh, "image/png")},
            data={
                "width": str(loaded_cfg.width),
                "render_mode": loaded_cfg.render_mode,
                "artistic_style": loaded_cfg.artistic_style,
                "color_mode": loaded_cfg.color_mode,
                "color_palette": loaded_cfg.color_palette,
                "crop_to_face": "false",
            },
        )
    assert web_resp.status_code == 200, web_resp.text
    assert web_resp.json()["text"] == expected_text
