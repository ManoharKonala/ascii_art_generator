"""Tier 1 E2E tests for exporters, animated media, CLI, GUI, Web UI, and benchmarks (F6-F11)."""

from __future__ import annotations

import io
import json
import math
import sys
import time
import tkinter as tk
import xml.etree.ElementTree as ET
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest
from PIL import Image

from ascii_studio.cli import main as cli_main
from ascii_studio.config import (
    ARTISTIC_STYLES,
    CHARACTER_SETS,
    COLOR_MODES,
    COLOR_PALETTES,
    PRESETS,
    RENDER_MODES,
    ASCIIRenderResult,
    RenderConfig,
)
from ascii_studio.exporters import (
    export_ansi,
    export_html,
    export_image,
    export_svg,
    export_text,
    render_to_pil_image,
)
from ascii_studio.gui import UltimateASCIIGUI, launch_gui
from ascii_studio.media import (
    export_ascii_gif,
    export_ascii_html_animation,
    export_ascii_video,
    is_animated_media,
    load_gif_frames,
    load_media_frames,
    load_video_frames,
    play_ascii_in_terminal,
    render_media_frames,
)
from ascii_studio.renderers import render_image

from .conftest import (
    REPO_ROOT,
    make_animated_gif,
    make_gradient_rgb,
    make_shapes_rgb,
    make_synthetic_video,
    pump_tk_until,
    run_art_generator_cli,
    run_benchmark_cli,
    save_rgb_png,
    tk_root,
)

pytestmark = pytest.mark.tier1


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


def _find_widgets(widget: tk.Misc, cls: type) -> List[tk.Misc]:
    found: List[tk.Misc] = []
    for child in widget.winfo_children():
        if isinstance(child, cls):
            found.append(child)
        found.extend(_find_widgets(child, cls))
    return found


# ---------------------------------------------------------------------------
# F6: Static Exporters (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f6_export_text_and_ansi(tmp_path: Path) -> None:
    res = render_image(
        make_shapes_rgb(64, 48),
        RenderConfig(width=28, color_mode="true_color", crop_to_face=False),
    )
    txt_path = tmp_path / "out.txt"
    ans_path = tmp_path / "out.ans"

    txt = export_text(res, txt_path)
    ansi = export_ansi(res, ans_path)

    assert txt == res.text
    assert txt_path.read_text(encoding="utf-8") == res.text
    assert "\x1b[38;2;" in ansi
    assert ans_path.read_text(encoding="utf-8") == ansi


def test_t1_f6_export_html_and_fragment(tmp_path: Path) -> None:
    from ascii_studio.exporters import render_html_fragment

    res = render_image(
        make_shapes_rgb(64, 48),
        RenderConfig(
            width=28, render_mode="half_block", color_mode="true_color", crop_to_face=False
        ),
    )
    html_path = tmp_path / "out.html"
    doc = export_html(res, html_path, title="E2E HTML")
    frag = render_html_fragment(res)

    assert "<!DOCTYPE html>" in doc
    assert '<pre id="art">' in doc
    assert html_path.read_text(encoding="utf-8") == doc
    assert "<pre" in frag
    assert "<span" in frag


def test_t1_f6_export_svg_valid_xml(tmp_path: Path) -> None:
    img = make_shapes_rgb(64, 48)
    for mode, color_mode in (("ascii", "none"), ("half_block", "true_color")):
        res = render_image(
            img, RenderConfig(width=24, render_mode=mode, color_mode=color_mode, crop_to_face=False)
        )
        svg_path = tmp_path / f"{mode}.svg"
        svg_text = export_svg(res, svg_path, font_size=12)
        root = ET.fromstring(svg_text)
        assert root.tag.endswith("svg")
        tags = {elem.tag.split("}")[-1] for elem in root.iter()}
        assert "rect" in tags
        assert "text" in tags
        assert svg_path.read_text(encoding="utf-8") == svg_text


def test_t1_f6_export_raster_png_jpg_webp(tmp_path: Path) -> None:
    res = render_image(
        make_shapes_rgb(64, 48),
        RenderConfig(width=24, color_mode="true_color", crop_to_face=False),
    )
    sizes = set()
    for ext, expected_fmt in (("png", "PNG"), ("jpg", "JPEG"), ("webp", "WEBP")):
        out = tmp_path / f"art.{ext}"
        export_image(res, out, font_size=12)
        assert out.exists()
        with Image.open(out) as loaded:
            assert loaded.format == expected_fmt
            sizes.add(loaded.size)
    assert len(sizes) == 1


def test_t1_f6_export_static_bytes_all_formats() -> None:
    from ascii_studio.exporters import export_static_bytes

    res = render_image(
        make_shapes_rgb(64, 48),
        RenderConfig(width=24, color_mode="true_color", crop_to_face=False),
    )
    expected_mimes = {
        "txt": "text/plain",
        "ansi": "text/plain",
        "html": "text/html",
        "svg": "image/svg+xml",
        "png": "image/png",
        "jpg": "image/jpeg",
        "webp": "image/webp",
    }
    for fmt, expected_mime in expected_mimes.items():
        raw, mime = export_static_bytes(res, fmt)
        assert isinstance(raw, bytes) and len(raw) > 0
        assert expected_mime in mime
        if fmt == "png":
            assert raw.startswith(b"\x89PNG")
        elif fmt == "jpg":
            assert raw.startswith(b"\xff\xd8")
        elif fmt == "webp":
            assert raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
        elif fmt == "svg":
            assert ET.fromstring(raw.decode("utf-8")).tag.endswith("svg")
        elif fmt == "html":
            assert "<html" in raw.decode("utf-8").lower()


def test_t1_f6_pil_cell_alignment_wide_grid() -> None:
    cols = 120
    fg_rgb = np.zeros((4, cols, 3), dtype=np.uint8)
    bg_rgb = np.zeros((4, cols, 3), dtype=np.uint8)
    for x in range(cols):
        fg_rgb[:, x] = (240, 240, 240)
        bg_rgb[:, x] = (220, 30, 30) if x % 2 == 0 else (30, 60, 220)
    res = ASCIIRenderResult(lines=("#" * cols,) * 4, fg_rgb=fg_rgb, bg_rgb=bg_rgb, mode="ascii")
    padding = 8
    img = render_to_pil_image(res, font_size=12, bg_color="#000000", padding=padding)
    arr = np.asarray(img)
    inner_w = img.width - 2 * padding
    assert inner_w >= cols
    cell_w = inner_w / cols
    cy = img.height // 2

    # First and last columns must retain distinct red/blue alternating cell alignment
    left_px = arr[cy, int(padding + 0.5 * cell_w)]
    right_px = arr[cy, int(padding + (cols - 0.5) * cell_w)]
    assert not np.array_equal(left_px, np.array([0, 0, 0], dtype=np.uint8))
    assert not np.array_equal(right_px, np.array([0, 0, 0], dtype=np.uint8))
    # Right padding margin stays pure background black
    assert tuple(int(v) for v in arr[cy, img.width - 2]) == (0, 0, 0)


# ---------------------------------------------------------------------------
# F7: Animated Media & Exporters (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f7_media_detection_and_gif_decode(tmp_path: Path) -> None:
    gif_path = make_animated_gif(tmp_path / "anim.gif", n_frames=4, size=(48, 36), duration_ms=90)
    png_path = save_rgb_png(make_shapes_rgb(48, 36), tmp_path / "static.png")

    assert is_animated_media(gif_path) is True
    assert is_animated_media(png_path) is False

    frames, durations = load_gif_frames(gif_path)
    assert len(frames) == 4
    assert len(durations) == 4
    assert all(f.shape == (36, 48, 3) and f.dtype == np.uint8 for f in frames)
    assert all(d >= 20 for d in durations)

    static_frames, static_durs = load_media_frames(png_path)
    assert len(static_frames) == 1
    assert len(static_durs) == 1


def test_t1_f7_video_decode_and_fps_sampling(tmp_path: Path) -> None:
    mp4_path = make_synthetic_video(tmp_path / "clip.mp4", n_frames=10, fps=24.0, size=(64, 48))
    assert is_animated_media(mp4_path) is True
    frames, durations = load_video_frames(mp4_path, max_frames=4, target_fps=12.0)
    assert 1 <= len(frames) <= 4
    assert len(durations) == len(frames)
    assert all(f.shape == (48, 64, 3) and f.dtype == np.uint8 for f in frames)
    assert all(d > 0 for d in durations)


def test_t1_f7_render_media_frames_stabilized_and_progress(tmp_path: Path) -> None:
    gif_path = make_animated_gif(tmp_path / "anim.gif", n_frames=4, size=(48, 36))
    progress_events: List[tuple[int, int]] = []
    cfg = RenderConfig(
        width=24, render_mode="half_block", color_mode="true_color", crop_to_face=True
    )

    results, durations = render_media_frames(
        gif_path,
        config=cfg,
        progress_cb=lambda done, total: progress_events.append((done, total)),
    )
    assert len(results) == 4
    assert len(durations) == 4
    assert progress_events == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert all(r.width == 24 for r in results)


def test_t1_f7_export_ascii_gif_roundtrip(tmp_path: Path) -> None:
    gif_path = make_animated_gif(tmp_path / "in.gif", n_frames=4, size=(48, 36))
    results, durations = render_media_frames(
        gif_path,
        config=RenderConfig(width=20, color_mode="true_color", crop_to_face=False),
    )
    out_gif = export_ascii_gif(results, durations, tmp_path / "out.gif", font_size=10)
    assert out_gif.exists()
    with Image.open(out_gif) as loaded:
        assert getattr(loaded, "is_animated", False) is True
        assert getattr(loaded, "n_frames", 0) == 4


def test_t1_f7_export_ascii_video_mp4_and_avi(tmp_path: Path) -> None:
    gif_path = make_animated_gif(tmp_path / "in.gif", n_frames=3, size=(48, 36))
    results, durations = render_media_frames(
        gif_path,
        config=RenderConfig(width=20, color_mode="true_color", crop_to_face=False),
    )
    for ext in ("mp4", "avi"):
        out_vid = export_ascii_video(results, durations, tmp_path / f"out.{ext}", font_size=10)
        assert out_vid.exists() and out_vid.stat().st_size > 0
        cap = cv2.VideoCapture(str(out_vid))
        try:
            assert cap.isOpened()
            assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 1
        finally:
            cap.release()


def test_t1_f7_export_html_animation_and_terminal_play(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gif_path = make_animated_gif(tmp_path / "in.gif", n_frames=3, size=(48, 36))
    results, durations = render_media_frames(
        gif_path,
        config=RenderConfig(width=20, color_mode="true_color", crop_to_face=False),
    )
    html_out = tmp_path / "anim.html"
    doc = export_ascii_html_animation(results, durations, html_out, title="E2E Anim")
    assert html_out.exists()
    assert "Pause" in doc and "speed" in doc
    assert "1 / 3" in doc

    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    play_ascii_in_terminal(results, durations, loops=1, use_ansi_color=True)
    streamed = buf.getvalue()
    assert "\x1b[2J" in streamed
    assert "\x1b[H" in streamed
    assert "\x1b[?25h" in streamed


# ---------------------------------------------------------------------------
# F8: CLI, Batch Mode, Legacy Facade & Entry Routing (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f8_cli_list_presets_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["--list-presets"])
    assert rc == 0
    out = capsys.readouterr().out
    for preset_name in PRESETS:
        assert preset_name in out

    proc = run_art_generator_cli(["--help"])
    assert proc.returncode == 0
    assert "--input" in proc.stdout
    assert "--batch" in proc.stdout
    assert "--format" in proc.stdout


def test_t1_f8_cli_single_image_formats(tmp_path: Path) -> None:
    src = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "in.png")
    ext_formats = (
        (".txt", "txt"),
        (".ans", "ansi"),
        (".html", "html"),
        (".svg", "svg"),
        (".png", "png"),
        (".jpg", "jpg"),
        (".webp", "webp"),
    )
    for ext, fmt in ext_formats:
        out_explicit = tmp_path / f"exp_{fmt}{ext}"
        rc1 = cli_main(
            [
                "--cli",
                "-i",
                str(src),
                "-o",
                str(out_explicit),
                "--width",
                "20",
                "-f",
                fmt,
                "--no-face-crop",
            ]
        )
        assert rc1 == 0
        assert out_explicit.exists() and out_explicit.stat().st_size > 0

        out_auto = tmp_path / f"auto_{fmt}{ext}"
        rc2 = cli_main(
            [
                "--cli",
                "-i",
                str(src),
                "-o",
                str(out_auto),
                "--width",
                "20",
                "-f",
                "auto",
                "--no-face-crop",
            ]
        )
        assert rc2 == 0
        assert out_auto.exists() and out_auto.stat().st_size > 0
        if fmt == "webp":
            with Image.open(out_auto) as im:
                assert im.format == "WEBP"


def test_t1_f8_cli_batch_directory_mode(tmp_path: Path) -> None:
    in_dir = tmp_path / "in_dir"
    out_dir = tmp_path / "out_dir"
    in_dir.mkdir()
    for name in ("one.png", "two.png", "three.png"):
        save_rgb_png(make_gradient_rgb(48, 36), in_dir / name)

    rc = cli_main(
        [
            "--cli",
            "--batch",
            "-i",
            str(in_dir),
            "-o",
            str(out_dir),
            "--format",
            "html",
            "--width",
            "20",
            "--no-face-crop",
        ]
    )
    assert rc == 0
    for stem in ("one", "two", "three"):
        target = out_dir / f"{stem}.html"
        assert target.exists()
        assert "<!DOCTYPE html>" in target.read_text(encoding="utf-8")


def test_t1_f8_cli_preset_color_and_config_roundtrip(tmp_path: Path) -> None:
    src = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "src.png")
    cfg_path = tmp_path / "saved_cfg.json"
    out_ans = tmp_path / "neon.ans"

    rc1 = cli_main(
        [
            "--cli",
            "-i",
            str(src),
            "-o",
            str(out_ans),
            "--preset",
            "cyberpunk_neon",
            "--color",
            "--width",
            "24",
            "--save-config",
            str(cfg_path),
        ]
    )
    assert rc1 == 0
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["color_mode"] == "palette"
    assert saved["color_palette"] == "neon"
    assert saved["width"] == 24

    out_reload = tmp_path / "reload.txt"
    rc2 = cli_main(["--cli", "-i", str(src), "-o", str(out_reload), "--load-config", str(cfg_path)])
    assert rc2 == 0
    assert out_reload.exists()


def test_t1_f8_art_generator_routing_cli_and_equals_flag(tmp_path: Path) -> None:
    src = save_rgb_png(make_shapes_rgb(48, 36), tmp_path / "eq.png")
    out = tmp_path / "eq.txt"
    proc = run_art_generator_cli(
        [f"--input={src}", f"--output={out}", "--width=24", "--no-face-crop"]
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) >= 1 and len(lines[0]) == 24


def test_t1_f8_legacy_facade_ultimate_ascii_generator(tmp_path: Path) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from art_generator import UltimateASCIIGenerator

    src = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "legacy.png")
    out_txt = tmp_path / "legacy.txt"
    out_png = tmp_path / "legacy_out.png"

    gen = UltimateASCIIGenerator()
    text, html_doc = gen.generate_ultimate_ascii(
        str(src), width=28, enable_color=True, color_palette="fire", crop_to_face=False
    )
    assert text
    assert "<!DOCTYPE html>" in html_doc

    gen.save_ascii_art(str(out_txt))
    gen.export_as_image(str(out_png), font_size=10)
    assert out_txt.read_text(encoding="utf-8") == text
    with Image.open(out_png) as im:
        assert im.format == "PNG"


# ---------------------------------------------------------------------------
# F9: Tkinter GUI Coexistence & Workflows (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f9_gui_instantiation_and_dynamic_registries() -> None:
    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        root.update_idletasks()
        combos = _find_widgets(root, ttk.Combobox)
        combo_sets = [tuple(cb.cget("values")) for cb in combos]

        assert tuple(PRESETS.keys()) in combo_sets
        assert tuple(RENDER_MODES) in combo_sets
        assert tuple(ARTISTIC_STYLES) in combo_sets
        assert tuple(COLOR_MODES) in combo_sets
        assert tuple(COLOR_PALETTES.keys()) in combo_sets
        assert tuple(CHARACTER_SETS.keys()) in combo_sets
        assert gui.text_widget is not None


def test_t1_f9_gui_preset_apply_and_config_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "gui_preset.json"
    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        gui.preset_var.set("cyberpunk_neon")
        gui.apply_selected_preset()
        assert gui.style_var.get() == "cyberpunk"
        assert gui.color_mode_var.get() == "palette"
        assert gui.palette_var.get() == "neon"

        # Modify custom fields and roundtrip save -> mutate -> load
        gui.char_set_var.set("custom")
        gui.custom_chars_var.set(" .oO@")
        gui.width_var.set(44)
        gui.dither_var.set(True)
        gui.invert_var.set(True)

        monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **_kw: str(cfg_file))
        gui.save_json_preset()
        assert cfg_file.exists()

        saved_payload = json.loads(cfg_file.read_text(encoding="utf-8"))
        saved_payload["aspect_ratio"] = 0.65
        saved_payload["auto_calibrate_font"] = False
        cfg_file.write_text(json.dumps(saved_payload), encoding="utf-8")

        gui.width_var.set(120)
        gui.dither_var.set(False)
        monkeypatch.setattr(filedialog, "askopenfilename", lambda **_kw: str(cfg_file))
        gui.load_json_preset()

        assert gui.width_var.get() == 44
        assert gui.custom_chars_var.get() == " .oO@"
        assert gui.dither_var.get() is True
        assert gui.invert_var.get() is True

        # Re-save to verify aspect_ratio & auto_calibrate_font are not silently dropped
        cfg_file_2 = tmp_path / "gui_preset_2.json"
        monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **_kw: str(cfg_file_2))
        gui.save_json_preset()
        re_saved = json.loads(cfg_file_2.read_text(encoding="utf-8"))
        assert re_saved["aspect_ratio"] == pytest.approx(0.65)
        assert re_saved["auto_calibrate_font"] is False


def test_t1_f9_gui_static_image_render_and_zoom(tmp_path: Path) -> None:
    png_path = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "gui_in.png")
    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        gui.width_var.set(28)
        gui.crop_face_var.set(False)
        gui.current_path = png_path
        gui.schedule_render(immediate=True)

        done = pump_tk_until(root, lambda: gui.current_result is not None, timeout_sec=8.0)
        assert done, "GUI background render did not finish within timeout"
        assert gui.current_result is not None
        assert gui.text_widget.get("1.0", "end-1c") == gui.current_result.text
        assert "28x" in gui.metrics_var.get()

        scales = _find_widgets(root, ttk.Scale)
        zoom_scales = [s for s in scales if int(round(float(s.cget("to")))) == 16]
        assert zoom_scales
        zoom_scales[0].set(12)
        root.update_idletasks()
        assert "12" in str(gui.text_widget.cget("font"))


def test_t1_f9_gui_source_preview_toggle(tmp_path: Path) -> None:
    png_path = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "preview.png")
    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        gui.width_var.set(24)
        gui.crop_face_var.set(False)
        gui.current_path = png_path
        gui.schedule_render(immediate=True)
        assert pump_tk_until(root, lambda: gui.current_result is not None, timeout_sec=8.0)

        checkbtns = [
            cb
            for cb in _find_widgets(root, ttk.Checkbutton)
            if "Show Source Preview" in str(cb.cget("text"))
        ]
        assert checkbtns
        src_id = str(gui.source_frame)
        assert src_id in gui.pane.panes()

        checkbtns[0].invoke()
        root.update_idletasks()
        assert gui.show_source_var.get() is False
        assert src_id not in gui.pane.panes()

        checkbtns[0].invoke()
        root.update_idletasks()
        assert gui.show_source_var.get() is True
        assert src_id in gui.pane.panes()


def test_t1_f9_gui_clean_exit_and_entry_coexistence() -> None:
    assert callable(launch_gui)
    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        gui.preset_var.set("portrait")
        gui.apply_selected_preset()
        root.update_idletasks()


# ---------------------------------------------------------------------------
# F10: Web UI & REST API (6 tests)
# ---------------------------------------------------------------------------


def test_t1_f10_web_health_and_spa_html(e2e_web_client) -> None:
    spa = e2e_web_client.get("/")
    assert spa.status_code == 200
    assert "text/html" in spa.headers.get("content-type", "")
    assert "<html" in spa.text.lower()
    # Self-contained SPA must not depend on external CDN scripts
    assert "cdn.jsdelivr.net" not in spa.text.lower()
    assert "unpkg.com" not in spa.text.lower()

    health = e2e_web_client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert isinstance(body, dict)
    assert body.get("status") in ("ok", "healthy", True) or "status" in body


def test_t1_f10_web_metadata_matches_config_registries(e2e_web_client) -> None:
    resp = e2e_web_client.get("/api/metadata")
    assert resp.status_code == 200
    meta = resp.json()
    serialized = json.dumps(meta)
    for mode in RENDER_MODES:
        assert mode in serialized
    for style in ARTISTIC_STYLES:
        assert style in serialized
    for color_mode in COLOR_MODES:
        assert color_mode in serialized
    for pal in COLOR_PALETTES:
        assert pal in serialized
    for preset in PRESETS:
        assert preset in serialized
    for charset in CHARACTER_SETS:
        assert charset in serialized


def test_t1_f10_web_render_uploaded_image(e2e_web_client, e2e_sample_png: Path) -> None:
    with e2e_sample_png.open("rb") as fh:
        resp = e2e_web_client.post(
            "/api/render",
            files={"file": ("sample.png", fh, "image/png")},
            data={
                "width": "30",
                "render_mode": "half_block",
                "artistic_style": "photorealistic",
                "color_mode": "true_color",
                "crop_to_face": "false",
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["text"]
    assert "<pre" in payload["html_fragment"]
    assert payload["elapsed_ms"] >= 0.0
    assert payload["width"] == 30
    assert payload["height"] >= 1


def test_t1_f10_web_render_builtin_sample_and_gif(
    e2e_web_client, e2e_animated_gif: Path
) -> None:
    sample_resp = e2e_web_client.post(
        "/api/render",
        data={"sample": "portrait_demo", "width": "24", "crop_to_face": "false"},
    )
    assert sample_resp.status_code == 200, sample_resp.text
    sample_data = sample_resp.json()
    assert sample_data["text"]
    assert "<pre" in sample_data["html_fragment"]

    with e2e_animated_gif.open("rb") as fh:
        gif_resp = e2e_web_client.post(
            "/api/render",
            files={"file": ("anim.gif", fh, "image/gif")},
            data={"width": "20", "color_mode": "true_color", "crop_to_face": "false"},
        )
    assert gif_resp.status_code == 200, gif_resp.text
    gif_data = gif_resp.json()
    assert gif_data.get("animated") is True or "frames" in gif_data
    assert len(gif_data["frames"]) == 4
    assert len(gif_data["durations_ms"]) == 4


def test_t1_f10_web_export_static_and_animated_formats(
    e2e_web_client, e2e_sample_png: Path, e2e_animated_gif: Path
) -> None:
    static_formats = {
        "txt": "text/plain",
        "ansi": "text/plain",
        "html": "text/html",
        "svg": "image/svg+xml",
        "png": "image/png",
        "jpg": "image/jpeg",
        "webp": "image/webp",
    }
    png_bytes = e2e_sample_png.read_bytes()
    for fmt, expected_mime in static_formats.items():
        resp = e2e_web_client.post(
            "/api/export",
            files={"file": ("sample.png", png_bytes, "image/png")},
            data={
                "format": fmt,
                "width": "20",
                "color_mode": "true_color",
                "crop_to_face": "false",
            },
        )
        assert resp.status_code == 200, f"{fmt} failed: {resp.text}"
        assert expected_mime in resp.headers.get("content-type", "")
        assert len(resp.content) > 0

    gif_bytes = e2e_animated_gif.read_bytes()
    for anim_fmt in ("gif", "html-anim"):
        resp = e2e_web_client.post(
            "/api/export",
            files={"file": ("anim.gif", gif_bytes, "image/gif")},
            data={"format": anim_fmt, "width": "20", "crop_to_face": "false"},
        )
        assert resp.status_code == 200, f"{anim_fmt} failed: {resp.text}"
        assert len(resp.content) > 0


def test_t1_f10_web_cli_entrypoint_and_help() -> None:
    from ascii_studio.web import create_app, launch_web
    from ascii_studio.web import main as web_main

    assert callable(create_app)
    assert callable(launch_web)
    assert callable(web_main)

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "ascii-studio-web" in pyproject_text
    assert "ascii_studio.web:main" in pyproject_text

    proc = run_art_generator_cli(["--web", "--help"])
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# F11: Reproducible Benchmark Suite (5 tests)
# ---------------------------------------------------------------------------


def test_t1_f11_benchmarks_quick_cli_exits_zero() -> None:
    proc = run_benchmark_cli(["--quick"])
    assert proc.returncode == 0, proc.stderr
    assert len(proc.stdout.strip()) > 0


def test_t1_f11_benchmarks_json_output_schema() -> None:
    proc = run_benchmark_cli(["--quick", "--json"])
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    records = _collect_benchmark_records(payload)
    assert len(records) >= 4
    for rec in records:
        assert float(rec["median_ms"]) > 0.0
        assert float(rec["min_ms"]) > 0.0
        assert float(rec["p95_ms"]) > 0.0
        throughput_vals = [
            float(v)
            for k, v in rec.items()
            if isinstance(v, (int, float))
            and any(tok in k.lower() for tok in ("throughput", "fps", "per_sec"))
        ]
        assert throughput_vals and all(val > 0.0 for val in throughput_vals)


def test_t1_f11_benchmarks_output_file_flag(tmp_path: Path) -> None:
    out_json = tmp_path / "bench.json"
    proc = run_benchmark_cli(["--quick", "--json", "--output", str(out_json)])
    assert proc.returncode == 0, proc.stderr
    assert out_json.exists()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(_collect_benchmark_records(parsed)) >= 4


def test_t1_f11_benchmarks_covers_modes_styles_exporters_media() -> None:
    proc = run_benchmark_cli(["--quick", "--json"])
    assert proc.returncode == 0, proc.stderr
    raw_lower = proc.stdout.lower()
    for expected_area in ("pipeline", "ascii", "half_block", "braille"):
        assert expected_area in raw_lower
    assert any(tok in raw_lower for tok in ("export", "png", "html", "svg"))
    assert any(tok in raw_lower for tok in ("media", "gif", "frames"))
    assert any(tok in raw_lower for tok in ("style", "woodcut", "synthwave", "minimalist"))


def test_t1_f11_benchmarks_reproducible_runs() -> None:
    proc1 = run_benchmark_cli(["--quick", "--json"])
    proc2 = run_benchmark_cli(["--quick", "--json"])
    assert proc1.returncode == 0 and proc2.returncode == 0
    recs1 = _collect_benchmark_records(json.loads(proc1.stdout))
    recs2 = _collect_benchmark_records(json.loads(proc2.stdout))
    assert len(recs1) == len(recs2) >= 4
    for r1, r2 in zip(recs1, recs2):
        assert set(r1.keys()) == set(r2.keys())
        for key in ("min_ms", "median_ms", "p95_ms"):
            assert math.isfinite(float(r1[key])) and float(r1[key]) > 0.0
            assert math.isfinite(float(r2[key])) and float(r2[key]) > 0.0
