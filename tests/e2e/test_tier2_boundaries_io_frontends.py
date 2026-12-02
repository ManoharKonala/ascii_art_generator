"""Tier 2 E2E boundary, corner-case, and negative tests for I/O and frontends (F6-F11)."""

from __future__ import annotations

import json
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Any, Dict, List

import numpy as np
import pytest
from PIL import Image, ImageDraw

from ascii_studio.cli import main as cli_main
from ascii_studio.config import ASCIIRenderResult, RenderConfig
from ascii_studio.exporters import (
    export_ansi,
    export_html,
    export_image,
    export_svg,
    export_text,
    render_to_pil_image,
)
from ascii_studio.gui import UltimateASCIIGUI
from ascii_studio.media import (
    export_ascii_gif,
    export_ascii_html_animation,
    export_ascii_video,
    load_gif_frames,
    load_media_frames,
    load_video_frames,
    render_media_frames,
)
from ascii_studio.renderers import render_image

from .conftest import (
    make_animated_gif,
    make_exif_rotated_jpeg,
    make_shapes_rgb,
    make_synthetic_video,
    pump_tk_until,
    run_art_generator_cli,
    run_benchmark_cli,
    save_rgb_png,
    tk_root,
)

pytestmark = pytest.mark.tier2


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


# ---------------------------------------------------------------------------
# F6: Static Exporters Boundaries (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f6_missing_parent_dirs_created(tmp_path: Path) -> None:
    res = render_image(
        make_shapes_rgb(48, 36),
        RenderConfig(width=20, color_mode="true_color", crop_to_face=False),
    )
    nested = tmp_path / "deep" / "nested" / "dir"
    export_text(res, nested / "out.txt")
    export_ansi(res, nested / "out.ans")
    export_html(res, nested / "out.html")
    export_svg(res, nested / "out.svg")
    export_image(res, nested / "out.png")
    export_image(res, nested / "out.jpg")
    export_image(res, nested / "out.webp")

    for fname in ("out.txt", "out.ans", "out.html", "out.svg", "out.png", "out.jpg", "out.webp"):
        assert (nested / fname).exists() and (nested / fname).stat().st_size > 0


def test_t2_f6_empty_ascii_render_result() -> None:
    from ascii_studio.exporters import export_static_bytes, render_html_fragment

    empty = ASCIIRenderResult(lines=())
    assert export_text(empty) == ""
    assert export_ansi(empty) == ""
    assert "<pre" in export_html(empty)
    assert "<pre" in render_html_fragment(empty)
    assert ET.fromstring(export_svg(empty)).tag.endswith("svg")
    pil = render_to_pil_image(empty)
    assert pil.width > 0 and pil.height > 0
    raw_png, mime = export_static_bytes(empty, "png")
    assert mime == "image/png" and raw_png.startswith(b"\x89PNG")


def test_t2_f6_html_and_svg_xss_special_chars() -> None:
    from ascii_studio.exporters import render_html_fragment

    res = ASCIIRenderResult(lines=("<script>alert(1)&\"'</script>",), mode="ascii")
    frag = render_html_fragment(res)
    doc = export_html(res, title='<img onerror="x">', bg_hex='red"><')
    svg = export_svg(res, bg_hex='red"><', fg_hex='blue"><')

    assert "<script>" not in frag
    assert "<script>" not in doc
    assert '<img onerror="x">' not in doc
    assert "&lt;script&gt;" in frag
    assert ET.fromstring(svg).tag.endswith("svg")


def test_t2_f6_export_static_bytes_invalid_format() -> None:
    from ascii_studio.exporters import export_static_bytes

    res = ASCIIRenderResult(lines=("##", "##"))
    for bad_fmt in ("exe", "", "pdf"):
        with pytest.raises(ValueError):
            export_static_bytes(res, bad_fmt)


def test_t2_f6_pil_extreme_font_sizes_and_single_cell() -> None:
    single = ASCIIRenderResult(lines=("@",))
    for font_size in (4, 48):
        img = render_to_pil_image(single, font_size=font_size)
        assert img.mode == "RGB"
        assert img.width > 0 and img.height > 0


def test_t2_f6_pil_braille_with_explicit_system_font() -> None:
    res_a = ASCIIRenderResult(lines=("\u2801\u2803",), mode="braille")
    res_b = ASCIIRenderResult(lines=("\u28ff\u28fe",), mode="braille")
    img_a = np.asarray(render_to_pil_image(res_a, font_size=14, font_path="consola.ttf"))
    img_b = np.asarray(render_to_pil_image(res_b, font_size=14, font_path="consola.ttf"))
    assert img_a.std() > 0.0 and img_b.std() > 0.0
    assert not np.array_equal(img_a, img_b)


# ---------------------------------------------------------------------------
# F7: Animated Media & Exporters Boundaries (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f7_mismatched_durations_length(tmp_path: Path) -> None:
    results = [ASCIIRenderResult(lines=(f"F{i}#", f"#{i}F")) for i in range(3)]
    for durations, label in (([80], "short"), ([60, 70, 80, 90, 100], "long")):
        gif_out = export_ascii_gif(results, durations, tmp_path / f"{label}.gif")
        with Image.open(gif_out) as loaded:
            assert getattr(loaded, "n_frames", 0) == 3

        vid_out = export_ascii_video(results, durations, tmp_path / f"{label}.mp4")
        assert vid_out.exists() and vid_out.stat().st_size > 0

        html_out = export_ascii_html_animation(results, durations, tmp_path / f"{label}.html")
        assert "1 / 3" in html_out


def test_t2_f7_max_frames_zero_and_negative(tmp_path: Path) -> None:
    gif_path = make_animated_gif(tmp_path / "in.gif", n_frames=3)
    mp4_path = make_synthetic_video(tmp_path / "in.mp4", n_frames=5)

    for fn, src in (
        (load_gif_frames, gif_path),
        (load_video_frames, mp4_path),
        (render_media_frames, gif_path),
    ):
        for bad_max in (0, -1):
            try:
                frames, durs = fn(src, max_frames=bad_max)
            except ValueError:
                continue
            assert len(frames) == 0 and len(durs) == 0


def test_t2_f7_empty_results_sequence_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        export_ascii_gif([], [], tmp_path / "empty.gif")
    with pytest.raises(ValueError):
        export_ascii_video([], [], tmp_path / "empty.mp4")
    with pytest.raises(ValueError):
        export_ascii_html_animation([], [], tmp_path / "empty.html")


def test_t2_f7_missing_parent_dirs_animated_exporters(tmp_path: Path) -> None:
    results = [ASCIIRenderResult(lines=("@@", "@@")), ASCIIRenderResult(lines=("..", ".."))]
    durs = [80, 80]
    base = tmp_path / "anim_nested" / "sub"
    gif_p = export_ascii_gif(results, durs, base / "out.gif")
    mp4_p = export_ascii_video(results, durs, base / "out.mp4")
    export_ascii_html_animation(results, durs, base / "out.html")

    assert gif_p.exists() and gif_p.stat().st_size > 0
    assert mp4_p.exists() and mp4_p.stat().st_size > 0
    assert (base / "out.html").exists() and (base / "out.html").stat().st_size > 0


def test_t2_f7_html_animation_escaping_and_script_injection() -> None:
    results = [ASCIIRenderResult(lines=("</script><script>alert(1)</script>",))]
    doc = export_ascii_html_animation(
        results,
        [80],
        title='</script><script>alert("xss")</script>',
        bg_hex='";alert(1)//',
        fg_hex='<img src=x>',
    )
    assert '</script><script>alert("xss")' not in doc
    assert "</script><script>alert(1)</script>" not in doc
    assert '";alert(1)//' not in doc


def test_t2_f7_gif_disposal2_and_static_exif_fallback(tmp_path: Path) -> None:
    # Disposal=2 transparent frame should not smear frame 0 red block into frame 1
    f0 = Image.new("RGBA", (48, 36), (0, 0, 0, 255))
    ImageDraw.Draw(f0).rectangle([2, 4, 20, 32], fill=(240, 20, 20, 255))
    f1 = Image.new("RGBA", (48, 36), (0, 0, 0, 0))
    ImageDraw.Draw(f1).rectangle([28, 4, 44, 32], fill=(20, 40, 240, 255))

    disp_gif = tmp_path / "disposal2.gif"
    f0.save(
        disp_gif,
        format="GIF",
        save_all=True,
        append_images=[f1],
        duration=80,
        loop=0,
        disposal=2,
    )
    frames, _ = load_gif_frames(disp_gif)
    assert len(frames) == 2
    # Left region on frame 1 should be cleared rather than retaining bright red
    assert int(frames[1][18, 10, 0]) < 80

    exif_jpg = make_exif_rotated_jpeg(tmp_path / "exif.jpg", raw_width=80, raw_height=40)
    static_frames, _ = load_media_frames(exif_jpg)
    assert len(static_frames) == 1
    assert static_frames[0].shape == (80, 40, 3)


# ---------------------------------------------------------------------------
# F8: CLI, Batch Mode & Routing Boundaries (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f8_cli_missing_input_and_nonexistent_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--cli"])
    assert exc_info.value.code != 0

    rc = cli_main(["--cli", "-i", "does_not_exist_999.png"])
    assert rc != 0
    assert capsys.readouterr().err


def test_t2_f8_cli_static_animated_format_mismatches(tmp_path: Path) -> None:
    png_path = save_rgb_png(make_shapes_rgb(48, 36), tmp_path / "static.png")
    gif_path = make_animated_gif(tmp_path / "anim.gif", n_frames=3)

    # Static input + animated format must fail cleanly and write no file
    for bad_fmt, ext in (
        ("gif", ".gif"),
        ("mp4", ".mp4"),
        ("avi", ".avi"),
        ("html-anim", ".html"),
    ):
        bad_out = tmp_path / f"bad_{bad_fmt}{ext}"
        rc_static_anim = cli_main(
            [
                "--cli",
                "-i",
                str(png_path),
                "-o",
                str(bad_out),
                "-f",
                bad_fmt,
                "--no-face-crop",
            ]
        )
        assert rc_static_anim != 0
        assert not bad_out.exists()

    # Binary static format without -o must fail cleanly
    rc_no_out = cli_main(["--cli", "-i", str(png_path), "-f", "png", "--no-face-crop"])
    assert rc_no_out != 0

    # Animated GIF + static format must export frame 0 cleanly
    frame0_png = tmp_path / "frame0.png"
    rc_anim_png = cli_main(
        [
            "--cli",
            "-i",
            str(gif_path),
            "-o",
            str(frame0_png),
            "-f",
            "png",
            "--width",
            "20",
            "--no-face-crop",
        ]
    )
    assert rc_anim_png == 0
    assert frame0_png.exists() and frame0_png.stat().st_size > 0
    with Image.open(frame0_png) as im:
        assert im.format == "PNG"

    frame0_svg = tmp_path / "frame0.svg"
    rc_anim_svg = cli_main(
        [
            "--cli",
            "-i",
            str(gif_path),
            "-o",
            str(frame0_svg),
            "-f",
            "svg",
            "--width",
            "20",
            "--no-face-crop",
        ]
    )
    assert rc_anim_svg == 0
    assert frame0_svg.exists() and frame0_svg.stat().st_size > 0
    assert ET.fromstring(frame0_svg.read_text(encoding="utf-8")).tag.endswith("svg")


def test_t2_f8_cli_batch_empty_dir_and_subdir_skip(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    assert cli_main(["--cli", "--batch", "-i", str(empty_dir)]) != 0

    mixed_dir = tmp_path / "mixed"
    mixed_dir.mkdir()
    (mixed_dir / "tricky.png").mkdir()  # subdirectory ending in .png must be skipped
    save_rgb_png(make_shapes_rgb(48, 36), mixed_dir / "valid.png")
    out_dir = tmp_path / "mixed_out"
    rc = cli_main(
        [
            "--cli",
            "--batch",
            "-i",
            str(mixed_dir),
            "-o",
            str(out_dir),
            "--width",
            "20",
            "--no-face-crop",
        ]
    )
    assert rc == 0
    assert (out_dir / "valid.txt").exists()


def test_t2_f8_cli_invalid_load_config_json(tmp_path: Path) -> None:
    src = save_rgb_png(make_shapes_rgb(48, 36), tmp_path / "src.png")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    rc1 = cli_main(["--cli", "-i", str(src), "--load-config", str(bad_json)])
    assert rc1 != 0

    bad_bounds = tmp_path / "bad_bounds.json"
    bad_bounds.write_text(json.dumps({"width": 9999}), encoding="utf-8")
    rc2 = cli_main(["--cli", "-i", str(src), "--load-config", str(bad_bounds)])
    assert rc2 != 0


def test_t2_f8_cli_load_config_and_preset_precedence(tmp_path: Path) -> None:
    src = save_rgb_png(make_shapes_rgb(48, 36), tmp_path / "src.png")
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({"width": 50, "crop_to_face": False}), encoding="utf-8")
    out_txt = tmp_path / "out.txt"

    rc = cli_main(
        [
            "--cli",
            "-i",
            str(src),
            "-o",
            str(out_txt),
            "--preset",
            "portrait",
            "--load-config",
            str(cfg_path),
            "--width",
            "30",
        ]
    )
    assert rc == 0
    lines = out_txt.read_text(encoding="utf-8").splitlines()
    assert len(lines[0]) == 30


def test_t2_f8_art_generator_invalid_flag_never_opens_gui() -> None:
    proc = run_art_generator_cli(["--unknown-flag-xyz"], timeout=10)
    assert proc.returncode != 0
    proc_batch = run_art_generator_cli(["--batch"], timeout=10)
    assert proc_batch.returncode != 0


# ---------------------------------------------------------------------------
# F9: Tkinter GUI Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f9_gui_worker_destroyed_root_close_safety(tmp_path: Path) -> None:
    png_path = save_rgb_png(make_shapes_rgb(160, 120), tmp_path / "heavy.png")
    thread_errors: List[object] = []
    orig_hook = threading.excepthook
    threading.excepthook = lambda args: thread_errors.append(args.exc_value)
    before_threads = set(threading.enumerate())
    spawned: List[threading.Thread] = []
    try:
        with tk_root() as root:
            gui = UltimateASCIIGUI(root)
            gui.width_var.set(160)
            gui.style_var.set("painting")
            gui.crop_face_var.set(False)
            gui.current_path = png_path
            gui.schedule_render(immediate=True)
            deadline = time.monotonic() + 0.05
            while time.monotonic() < deadline:
                root.update()
                time.sleep(0.005)
            spawned = [t for t in threading.enumerate() if t not in before_threads]
        for t in spawned:
            t.join(timeout=5.0)
    finally:
        threading.excepthook = orig_hook

    assert thread_errors == []


def test_t2_f9_gui_malformed_json_preset_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{broken json", encoding="utf-8")
    invalid_cfg = tmp_path / "invalid_cfg.json"
    invalid_cfg.write_text(json.dumps({"width": 9999}), encoding="utf-8")

    errors: List[tuple] = []
    monkeypatch.setattr(messagebox, "showerror", lambda *a, **kw: errors.append(a))

    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        for p in (bad_json, invalid_cfg):
            monkeypatch.setattr(filedialog, "askopenfilename", lambda p=p, **_kw: str(p))
            gui.load_json_preset()

    assert len(errors) == 2


def test_t2_f9_gui_actions_before_render(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: List[tuple] = []
    monkeypatch.setattr(messagebox, "showwarning", lambda *a, **kw: warnings.append(a))
    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        gui.copy_to_clipboard()
        gui.export_any()

    assert len(warnings) == 2


def test_t2_f9_gui_text_widget_readonly_and_tag_pruning(tmp_path: Path) -> None:
    img1 = np.zeros((48, 48, 3), dtype=np.uint8)
    for y in range(48):
        for x in range(48):
            img1[y, x] = ((x * 5) % 256, (y * 5) % 256, ((x + y) * 3) % 256)
    img2 = np.roll(img1, shift=17, axis=1)
    p1 = save_rgb_png(img1, tmp_path / "c1.png")
    p2 = save_rgb_png(img2, tmp_path / "c2.png")

    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        gui.color_mode_var.set("true_color")
        gui.width_var.set(30)
        gui.crop_face_var.set(False)

        gui.current_path = p1
        gui.schedule_render(immediate=True)
        assert pump_tk_until(root, lambda: gui.current_result is not None, timeout_sec=8.0)
        tags_after_first = len(gui.text_widget.tag_names())

        # Read-only protection check
        if str(gui.text_widget.cget("state")) != "disabled":
            before_txt = gui.text_widget.get("1.0", "end-1c")
            gui.text_widget.focus_set()
            gui.text_widget.event_generate("<KeyPress-Z>")
            root.update()
            assert gui.text_widget.get("1.0", "end-1c") == before_txt

        gui.current_result = None
        gui.current_path = p2
        gui.schedule_render(immediate=True)
        assert pump_tk_until(root, lambda: gui.current_result is not None, timeout_sec=8.0)
        tags_after_second = len(gui.text_widget.tag_names())

        # Tag set must be pruned or bounded across distinct colored renders
        assert tags_after_second <= max(tags_after_first + 20, 600)
        assert tags_after_second < tags_after_first * 1.5 + 20


def test_t2_f9_gui_stale_render_sequence_discarded(tmp_path: Path) -> None:
    png_path = save_rgb_png(make_shapes_rgb(64, 48), tmp_path / "seq.png")
    with tk_root() as root:
        gui = UltimateASCIIGUI(root)
        gui.crop_face_var.set(False)
        gui.current_path = png_path

        gui.width_var.set(20)
        gui.schedule_render(immediate=True)
        gui.width_var.set(44)
        gui.schedule_render(immediate=True)

        assert pump_tk_until(
            root,
            lambda: gui.current_result is not None and gui.current_result.width == 44,
            timeout_sec=8.0,
        )
        settle_end = time.monotonic() + 0.25
        while time.monotonic() < settle_end:
            root.update_idletasks()
            root.update()
            time.sleep(0.02)
        assert gui.current_result is not None
        assert gui.current_result.width == 44


# ---------------------------------------------------------------------------
# F10: Web UI & REST API Boundaries (6 tests)
# ---------------------------------------------------------------------------


def test_t2_f10_web_render_missing_and_empty_payload(e2e_web_client) -> None:
    r_missing = e2e_web_client.post("/api/render", data={"width": "24"})
    assert r_missing.status_code in (400, 422)

    r_empty = e2e_web_client.post(
        "/api/render",
        files={"file": ("empty.png", b"", "image/png")},
        data={"width": "24"},
    )
    assert r_empty.status_code in (400, 422)


def test_t2_f10_web_render_corrupt_image_bytes(e2e_web_client) -> None:
    resp = e2e_web_client.post(
        "/api/render",
        files={"file": ("bad.png", b"not-a-valid-image-payload", "image/png")},
        data={"width": "24"},
    )
    assert resp.status_code in (400, 422)


def test_t2_f10_web_render_invalid_config_fields(e2e_web_client, e2e_sample_png: Path) -> None:
    png_bytes = e2e_sample_png.read_bytes()
    for bad_data in (
        {"width": "2"},
        {"render_mode": "bogus_mode"},
        {"gamma": "-1.0"},
    ):
        resp = e2e_web_client.post(
            "/api/render",
            files={"file": ("sample.png", png_bytes, "image/png")},
            data=bad_data,
        )
        assert resp.status_code in (400, 422)


def test_t2_f10_web_render_unknown_sample_name(e2e_web_client) -> None:
    resp = e2e_web_client.post(
        "/api/render",
        data={"sample": "does_not_exist_sample_xyz", "width": "24"},
    )
    assert resp.status_code in (400, 404, 422)


def test_t2_f10_web_export_unsupported_format(e2e_web_client, e2e_sample_png: Path) -> None:
    png_bytes = e2e_sample_png.read_bytes()
    for bad_fmt in ("pdf", "exe"):
        resp = e2e_web_client.post(
            "/api/export",
            files={"file": ("sample.png", png_bytes, "image/png")},
            data={"format": bad_fmt, "width": "20"},
        )
        assert resp.status_code in (400, 422)


def test_t2_f10_web_export_static_gif_format_mismatch(
    e2e_web_client, e2e_sample_png: Path
) -> None:
    png_bytes = e2e_sample_png.read_bytes()
    for anim_fmt in ("gif", "mp4"):
        resp = e2e_web_client.post(
            "/api/export",
            files={"file": ("sample.png", png_bytes, "image/png")},
            data={"format": anim_fmt, "width": "20"},
        )
        assert resp.status_code in (400, 422)


# ---------------------------------------------------------------------------
# F11: Benchmark Suite Boundaries (5 tests)
# ---------------------------------------------------------------------------


def test_t2_f11_benchmarks_invalid_cli_flag() -> None:
    proc = run_benchmark_cli(["--nonexistent-flag-xyz"])
    assert proc.returncode != 0


def test_t2_f11_benchmarks_output_nested_missing_dir(tmp_path: Path) -> None:
    nested = tmp_path / "bench_a" / "bench_b" / "report.json"
    proc = run_benchmark_cli(["--quick", "--json", "--output", str(nested)])
    assert proc.returncode == 0, proc.stderr
    assert nested.exists()
    parsed = json.loads(nested.read_text(encoding="utf-8"))
    assert len(_collect_benchmark_records(parsed)) >= 4


def test_t2_f11_benchmarks_output_without_json_flag(tmp_path: Path) -> None:
    out_txt = tmp_path / "report.txt"
    proc = run_benchmark_cli(["--quick", "--output", str(out_txt)])
    assert proc.returncode == 0, proc.stderr
    assert out_txt.exists() and len(out_txt.read_text(encoding="utf-8").strip()) > 0


def test_t2_f11_benchmarks_metrics_non_negative_and_p95_ge_min() -> None:
    proc = run_benchmark_cli(["--quick", "--json"])
    assert proc.returncode == 0, proc.stderr
    records = _collect_benchmark_records(json.loads(proc.stdout))
    assert records
    for rec in records:
        min_ms = float(rec["min_ms"])
        med_ms = float(rec["median_ms"])
        p95_ms = float(rec["p95_ms"])
        assert 0.0 <= min_ms <= med_ms + 1e-6
        assert med_ms <= p95_ms + 1e-6


def test_t2_f11_benchmarks_no_cwd_side_effects(tmp_path: Path) -> None:
    isolated_cwd = tmp_path / "bench_cwd"
    isolated_cwd.mkdir()
    proc = run_benchmark_cli(["--quick", "--json"], cwd=isolated_cwd)
    assert proc.returncode == 0, proc.stderr
    assert list(isolated_cwd.iterdir()) == []
