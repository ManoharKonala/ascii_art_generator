"""Tier 4 E2E tests: multi-step real-world application workflows (T4-01..T4-07)."""

from __future__ import annotations

import io
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Dict, List

import cv2
import pytest
from PIL import Image

from ascii_studio.cli import main as cli_main
from ascii_studio.config import ARTISTIC_STYLES, PRESETS, RENDER_MODES, RenderConfig
from ascii_studio.exporters import (
    export_ansi,
    export_html,
    export_image,
    export_svg,
    export_text,
)
from ascii_studio.gui import UltimateASCIIGUI
from ascii_studio.media import (
    export_ascii_gif,
    export_ascii_html_animation,
    export_ascii_video,
    play_ascii_in_terminal,
    render_media_frames,
)
from ascii_studio.renderers import render_image

from .conftest import (
    make_animated_gif,
    make_exif_rotated_jpeg,
    make_gradient_rgb,
    make_shapes_rgb,
    make_synthetic_video,
    pump_tk_until,
    run_art_generator_cli,
    run_benchmark_cli,
    save_rgb_png,
    tk_root,
)

pytestmark = pytest.mark.tier4


def _collect_benchmark_records(obj: Any) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if isinstance(obj, dict):
        if "median_ms" in obj or "min_ms" in obj or "p95_ms" in obj:
            records.append(obj)
        for v in obj.values():
            records.extend(_collect_benchmark_records(v))
    elif isinstance(obj, list):
        for item in obj:
            records.extend(_collect_benchmark_records(item))
    return records


def test_t4_portrait_pipeline_multi_export(tmp_path: Path) -> None:
    from ascii_studio.pipeline import make_sample_image

    portrait = make_sample_image("portrait_demo", width=240, height=180)
    out_dir = tmp_path / "studio" / "exports"

    for preset_name in ("portrait", "quadrant_hd", "woodcut_print"):
        assert preset_name in PRESETS
        cfg = RenderConfig.from_preset(preset_name, width=36)
        res = render_image(portrait, cfg)
        assert res.width == 36 and res.height >= 1

        prefix = out_dir / preset_name
        export_text(res, prefix / "art.txt")
        ansi_str = export_ansi(res, prefix / "art.ans")
        html_str = export_html(res, prefix / "art.html", title=f"Workflow {preset_name}")
        svg_str = export_svg(res, prefix / "art.svg")
        export_image(res, prefix / "art.png", font_size=10)
        export_image(res, prefix / "art.jpg", font_size=10)
        export_image(res, prefix / "art.webp", font_size=10)

        assert (prefix / "art.txt").read_text(encoding="utf-8") == res.text
        if cfg.color_mode != "none":
            assert "\x1b[38;2;" in ansi_str
        assert '<pre id="art">' in html_str
        assert ET.fromstring(svg_str).tag.endswith("svg")
        for ext, fmt in (("png", "PNG"), ("jpg", "JPEG"), ("webp", "WEBP")):
            with Image.open(prefix / f"art.{ext}") as im:
                assert im.format == fmt


def test_t4_synthetic_video_to_gif_mp4_html_anim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_path = make_synthetic_video(
        tmp_path / "motion.mp4", n_frames=8, fps=24.0, size=(64, 48)
    )
    cfg = RenderConfig(
        width=24, render_mode="half_block", color_mode="true_color", crop_to_face=True
    )
    results, durs = render_media_frames(video_path, config=cfg, max_frames=6, target_fps=18.0)
    assert 2 <= len(results) <= 6
    assert len(durs) == len(results)
    assert all(r.width == 24 and r.height == results[0].height for r in results)

    out_dir = tmp_path / "video_out"
    gif_out = export_ascii_gif(results, durs, out_dir / "ascii.gif", font_size=9)
    mp4_out = export_ascii_video(results, durs, out_dir / "ascii.mp4", font_size=9)
    html_out = out_dir / "ascii_player.html"
    doc = export_ascii_html_animation(results, durs, html_out, title="Video Workflow")

    with Image.open(gif_out) as im:
        assert getattr(im, "n_frames", 0) == len(results)
    cap = cv2.VideoCapture(str(mp4_out))
    try:
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 1
    finally:
        cap.release()
    assert f"1 / {len(results)}" in doc

    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    play_ascii_in_terminal(results, durs, loops=1, use_ansi_color=True)
    assert "\x1b[?25h" in buf.getvalue()


def test_t4_batch_cli_studio_pipeline(tmp_path: Path) -> None:
    in_dir = tmp_path / "batch_in"
    in_dir.mkdir()
    save_rgb_png(make_gradient_rgb(64, 48), in_dir / "01_grad.png")
    save_rgb_png(make_shapes_rgb(64, 48), in_dir / "02_shapes.png")
    make_exif_rotated_jpeg(in_dir / "03_exif.jpg", raw_width=64, raw_height=48)
    save_rgb_png(make_shapes_rgb(80, 60), in_dir / "04_blueprint.png")
    (in_dir / "notes.txt").write_text("non-media ignored", encoding="utf-8")
    (in_dir / "nested_sub.png").mkdir()

    out_dir = tmp_path / "batch_out" / "nested"
    proc = run_art_generator_cli(
        [
            "--cli",
            "--batch",
            "-i",
            str(in_dir),
            "-o",
            str(out_dir),
            "--preset",
            "cyberpunk_neon",
            "--color",
            "--width",
            "24",
            "--no-face-crop",
            "--format",
            "png",
        ],
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    for stem in ("01_grad", "02_shapes", "03_exif", "04_blueprint"):
        png = out_dir / f"{stem}.png"
        assert png.exists()
        with Image.open(png) as im:
            assert im.format == "PNG"
    assert not (out_dir / "notes.png").exists()


def test_t4_web_studio_interactive_session(
    e2e_web_client, tmp_path: Path
) -> None:
    spa = e2e_web_client.get("/")
    assert spa.status_code == 200 and "text/html" in spa.headers.get("content-type", "")
    assert e2e_web_client.get("/api/health").status_code == 200

    meta = e2e_web_client.get("/api/metadata").json()
    meta_str = json.dumps(meta)
    assert "quadrant" in meta_str and "synthwave" in meta_str

    sample_render = e2e_web_client.post(
        "/api/render",
        data={
            "sample": "portrait_demo",
            "width": "26",
            "render_mode": "quadrant",
            "artistic_style": "synthwave",
            "color_mode": "true_color",
            "crop_to_face": "false",
        },
    )
    assert sample_render.status_code == 200, sample_render.text
    assert "<pre" in sample_render.json()["html_fragment"]

    png_path = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "upload.png")
    png_bytes = png_path.read_bytes()
    upload_render = e2e_web_client.post(
        "/api/render",
        files={"file": ("upload.png", png_bytes, "image/png")},
        data={
            "width": "24",
            "render_mode": "halftone",
            "artistic_style": "noir",
            "color_mode": "palette",
            "color_palette": "sunset",
            "crop_to_face": "false",
        },
    )
    assert upload_render.status_code == 200, upload_render.text

    for fmt in ("html", "svg", "png"):
        exp = e2e_web_client.post(
            "/api/export",
            files={"file": ("upload.png", png_bytes, "image/png")},
            data={
                "format": fmt,
                "width": "24",
                "render_mode": "halftone",
                "artistic_style": "noir",
                "color_mode": "palette",
                "color_palette": "sunset",
                "crop_to_face": "false",
            },
        )
        assert exp.status_code == 200, exp.text
        assert len(exp.content) > 0

    gif_path = make_animated_gif(tmp_path / "session.gif", n_frames=3, size=(48, 36))
    gif_bytes = gif_path.read_bytes()
    gif_render = e2e_web_client.post(
        "/api/render",
        files={"file": ("session.gif", gif_bytes, "image/gif")},
        data={"width": "18", "color_mode": "true_color", "crop_to_face": "false"},
    )
    assert gif_render.status_code == 200
    assert len(gif_render.json()["frames"]) == 3

    for anim_fmt in ("gif", "html-anim"):
        anim_exp = e2e_web_client.post(
            "/api/export",
            files={"file": ("session.gif", gif_bytes, "image/gif")},
            data={"format": anim_fmt, "width": "18", "crop_to_face": "false"},
        )
        assert anim_exp.status_code == 200 and len(anim_exp.content) > 0


def test_t4_tkinter_gui_and_web_coexistence(
    e2e_web_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "coexist.png")
    preset_json = tmp_path / "coexist_preset.json"
    html_export = tmp_path / "coexist_gui.html"

    monkeypatch.setattr(messagebox, "showinfo", lambda *_a, **_kw: None)

    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        gui.width_var.set(24)
        gui.mode_var.set("quadrant")
        gui.style_var.set("woodcut")
        gui.color_mode_var.set("true_color")
        gui.crop_face_var.set(False)
        gui.current_path = src
        gui.schedule_render(immediate=True)

        assert pump_tk_until(root, lambda: gui.current_result is not None, timeout_sec=8.0)
        assert gui.current_result is not None
        gui_text = gui.current_result.text

        monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **_kw: str(preset_json))
        gui.save_json_preset()

        monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **_kw: str(html_export))
        gui.export_any()
        assert html_export.exists() and "<pre" in html_export.read_text(encoding="utf-8")

    saved_cfg = json.loads(preset_json.read_text(encoding="utf-8"))
    with src.open("rb") as fh:
        web_resp = e2e_web_client.post(
            "/api/render",
            files={"file": ("coexist.png", fh, "image/png")},
            data={
                "width": str(saved_cfg["width"]),
                "render_mode": saved_cfg["render_mode"],
                "artistic_style": saved_cfg["artistic_style"],
                "color_mode": saved_cfg["color_mode"],
                "crop_to_face": "false",
            },
        )
    assert web_resp.status_code == 200, web_resp.text
    assert web_resp.json()["text"] == gui_text

    assert run_art_generator_cli(["--help"]).returncode == 0
    assert run_art_generator_cli(["--web", "--help"]).returncode == 0


def test_t4_benchmark_suite_and_json_validation(tmp_path: Path) -> None:
    report_path = tmp_path / "bench_report.json"
    proc = run_benchmark_cli(["--quick", "--json", "--output", str(report_path)])
    assert proc.returncode == 0, proc.stderr
    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = _collect_benchmark_records(report)
    assert len(records) >= 4
    for rec in records:
        assert 0.0 <= float(rec["min_ms"]) <= float(rec["median_ms"]) <= float(rec["p95_ms"]) + 1e-6

    # Re-render a benchmarked R2 mode+style directly to verify engine quality
    assert "box_edge" in RENDER_MODES and "thermal" in ARTISTIC_STYLES
    res = render_image(
        make_shapes_rgb(64, 48),
        RenderConfig(
            width=24,
            render_mode="box_edge",
            artistic_style="thermal",
            color_mode="true_color",
            crop_to_face=False,
        ),
    )
    assert res.width == 24 and res.height >= 1 and res.fg_rgb is not None


def test_t4_cli_config_save_edit_batch_export_roundtrip(
    e2e_web_client, tmp_path: Path
) -> None:
    in_dir = tmp_path / "roundtrip_in"
    out_dir = tmp_path / "roundtrip_out"
    in_dir.mkdir()
    p1 = save_rgb_png(make_shapes_rgb(64, 48), in_dir / "item1.png")
    save_rgb_png(make_gradient_rgb(64, 48), in_dir / "item2.png")

    cfg_path = tmp_path / "roundtrip_cfg.json"
    assert cli_main(
        ["--cli", "-i", str(p1), "--width", "24", "--no-face-crop", "--save-config", str(cfg_path)]
    ) == 0

    edited = json.loads(cfg_path.read_text(encoding="utf-8"))
    edited["artistic_style"] = "synthwave"
    edited["render_mode"] = "box_edge"
    edited["color_mode"] = "true_color"
    cfg_path.write_text(json.dumps(edited, indent=2), encoding="utf-8")

    for fmt, ext in (("svg", ".svg"), ("webp", ".webp")):
        rc = cli_main(
            [
                "--cli",
                "--batch",
                "-i",
                str(in_dir),
                "-o",
                str(out_dir / fmt),
                "--load-config",
                str(cfg_path),
                "--format",
                fmt,
            ]
        )
        assert rc == 0
        assert (out_dir / fmt / f"item1{ext}").exists()
        assert (out_dir / fmt / f"item2{ext}").exists()

    expected_res = render_image(p1, RenderConfig.from_dict(edited))
    with p1.open("rb") as fh:
        web_resp = e2e_web_client.post(
            "/api/render",
            files={"file": ("item1.png", fh, "image/png")},
            data={
                "width": str(edited["width"]),
                "render_mode": edited["render_mode"],
                "artistic_style": edited["artistic_style"],
                "color_mode": edited["color_mode"],
                "crop_to_face": "false",
            },
        )
    assert web_resp.status_code == 200, web_resp.text
    assert web_resp.json()["text"] == expected_res.text
