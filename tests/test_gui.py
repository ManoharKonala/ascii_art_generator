import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
import pytest
from PIL import Image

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
from ascii_studio.gui import UltimateASCIIGUI


def _pump(root: tk.Misc) -> None:
    root.update_idletasks()
    root.update()


def _save_png(path: Path) -> None:
    arr = np.zeros((48, 64, 3), dtype=np.uint8)
    arr[10:38, 12:52] = (210, 130, 70)
    Image.fromarray(arr).save(path)


@pytest.fixture(scope="module")
def tk_root():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    yield root
    try:
        root.destroy()
    except tk.TclError:
        pass


@pytest.fixture()
def gui(tk_root):
    win = tk.Toplevel(tk_root)
    win.withdraw()
    app = UltimateASCIIGUI(win)  # type: ignore[arg-type]
    _pump(win)
    yield app
    try:
        if app._is_alive():
            win.destroy()
    except tk.TclError:
        pass


def test_gui_init_defaults_and_readonly_text(gui):
    assert set(PRESETS.keys()) == set(PRESETS)
    assert tuple(RENDER_MODES)
    assert tuple(ARTISTIC_STYLES)
    assert tuple(COLOR_MODES)
    assert tuple(COLOR_PALETTES.keys())
    assert tuple(CHARACTER_SETS.keys())
    assert str(gui.text_widget.cget("state")) == "disabled"


def test_gui_preset_switching_and_custom_chars_clear(gui):
    gui.custom_chars_var.set("XYZ")
    for preset_name in ("vibrant_painting", "portrait"):
        gui.preset_var.set(preset_name)
        gui.apply_selected_preset()
        cfg = gui._build_config()
        expected = RenderConfig.from_preset(preset_name)
        assert cfg == expected
        assert gui.custom_chars_var.get() == ""


def test_gui_renderconfig_full_field_roundtrip(gui):
    cfg = RenderConfig(
        width=72,
        character_set="ultra_sharp",
        custom_chars="",
        render_mode="directional",
        artistic_style="comic",
        color_mode="palette",
        color_palette="neon",
        smooth_palette=False,
        clahe_clip_limit=4.2,
        bilateral_d=5,
        unsharp_strength=2.2,
        edge_enhancement=0.35,
        directional_threshold=0.45,
        use_s_curve=False,
        dither=True,
        crop_to_face=False,
        invert=True,
        brightness=0.15,
        contrast=1.35,
        gamma=1.4,
        aspect_ratio=0.62,
        auto_calibrate_font=False,
        font_path=None,
    )
    gui._apply_config_to_vars(cfg)
    assert gui._build_config() == cfg


def test_gui_schedule_render_and_completion(gui, tmp_path):
    png = tmp_path / "sample.png"
    _save_png(png)
    gui.current_path = png
    gui.width_var.set(32)
    gui.crop_face_var.set(False)
    gui.schedule_render(immediate=True)

    deadline = time.monotonic() + 5.0
    while gui.current_result is None and time.monotonic() < deadline:
        _pump(gui.root)
        time.sleep(0.02)

    assert gui.current_result is not None
    assert str(gui.text_widget.cget("state")) == "disabled"
    assert "32x" in gui.metrics_var.get()
    assert len(gui.text_widget.get("1.0", "end-1c").strip()) > 0


def test_gui_stale_sequence_discarded(gui, tmp_path):
    sentinel = ASCIIRenderResult(lines=("SENTINEL",), mode="ascii")
    gui.current_result = sentinel
    gui._render_seq = 5
    stale = ASCIIRenderResult(lines=("STALE",), mode="ascii")
    gui._on_render_complete(
        seq=4,
        path=tmp_path / "x.png",
        cfg=RenderConfig(),
        payload={"animated": False, "result": stale},
        error=None,
    )
    assert gui.current_result is sentinel


def test_gui_worker_close_guard(gui, tmp_path):
    res = ASCIIRenderResult(lines=("OK",), mode="ascii")
    gui.current_path = tmp_path / "x.png"
    gui.anim_results = [res]
    gui.anim_durations = [50]
    gui.anim_playing = True
    gui.root.destroy()

    assert gui._destroyed is True
    assert gui._is_alive() is False
    # Calling handlers after destroy must never raise TclError/RuntimeError
    gui.schedule_render(immediate=True)
    gui._tick_animation()
    gui._stop_animation()
    gui._on_render_complete(
        seq=gui._render_seq,
        path=tmp_path / "x.png",
        cfg=RenderConfig(),
        payload={"animated": False, "result": res},
        error=None,
    )


def test_gui_text_tag_pruning(gui):
    fg_a = np.array([[[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    fg_b = np.array([[[0, 0, 255], [255, 255, 0]]], dtype=np.uint8)
    res_a = ASCIIRenderResult(lines=("AB",), fg_rgb=fg_a, mode="ascii")
    res_b = ASCIIRenderResult(lines=("CD",), fg_rgb=fg_b, mode="ascii")
    res_mono = ASCIIRenderResult(lines=("EF",), mode="ascii")

    gui._display_result(res_a)
    assert gui._configured_tags == {"fff0000", "f00ff00"}
    gui._display_result(res_b)
    assert gui._configured_tags == {"f0000ff", "fffff00"}
    assert "fff0000" not in gui.text_widget.tag_names()
    gui._display_result(res_mono)
    assert gui._configured_tags == set()
    assert "f0000ff" not in gui.text_widget.tag_names()


def test_gui_text_widget_ignores_user_edits(gui):
    res = ASCIIRenderResult(lines=("ORIGINAL",), mode="ascii")
    gui._display_result(res)
    gui.text_widget.insert("1.0", "HACK")
    assert gui.text_widget.get("1.0", "end-1c") == "ORIGINAL"


def test_gui_source_panel_toggle_refreshes_preview(gui, tmp_path):
    png = tmp_path / "preview.png"
    _save_png(png)

    gui.show_source_var.set(False)
    gui._toggle_source_panel()
    assert str(gui.source_frame) not in gui.pane.panes()

    gui.current_path = png
    gui.current_result = ASCIIRenderResult(lines=("OK",), mode="ascii")
    gui.show_source_var.set(True)
    gui._toggle_source_panel()
    assert str(gui.source_frame) in gui.pane.panes()
    assert gui._preview_photo is not None


def test_gui_json_preset_save_load_and_error_dialogs(gui, tmp_path, monkeypatch):
    preset_file = tmp_path / "nested" / "my_preset.json"
    errors: list[tuple[str, str]] = []
    monkeypatch.setattr(messagebox, "showerror", lambda t, m: errors.append((t, m)))

    cfg = RenderConfig(
        width=66,
        bilateral_d=3,
        unsharp_strength=1.9,
        directional_threshold=0.41,
        aspect_ratio=0.58,
        auto_calibrate_font=False,
    )
    gui._apply_config_to_vars(cfg)
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **kw: str(preset_file))
    gui.save_json_preset()
    assert preset_file.exists()

    gui.width_var.set(120)
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **kw: str(preset_file))
    gui.load_json_preset()
    assert gui._build_config() == cfg
    assert not errors

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{bad", encoding="utf-8")
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **kw: str(bad_json))
    gui.load_json_preset()
    assert len(errors) == 1

    not_dict = tmp_path / "list.json"
    not_dict.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **kw: str(not_dict))
    gui.load_json_preset()
    assert len(errors) == 2

    bad_vals = tmp_path / "bad_vals.json"
    bad_vals.write_text(json.dumps({"width": 9999}), encoding="utf-8")
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **kw: str(bad_vals))
    gui.load_json_preset()
    assert len(errors) == 3


def test_gui_zoom_animation_and_export_dispatch(gui, tmp_path, monkeypatch):
    gui._on_zoom_change("11")
    assert gui.zoom_var.get() == 11

    f0 = ASCIIRenderResult(lines=("AA",), mode="ascii")
    f1 = ASCIIRenderResult(lines=("BB",), mode="ascii")
    gui.anim_results = [f0, f1]
    gui.anim_durations = [50, 50]
    gui.current_result = f0

    gui.toggle_animation()
    assert gui.anim_playing is True
    gui.toggle_animation()
    assert gui.anim_playing is False

    infos: list[tuple[str, str]] = []
    monkeypatch.setattr(messagebox, "showinfo", lambda t, m: infos.append((t, m)))

    out_gif = tmp_path / "anim.gif"
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **kw: str(out_gif))
    gui.export_any()
    assert out_gif.exists()

    gui.anim_results = []
    out_png = tmp_path / "static.png"
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **kw: str(out_png))
    gui.export_any()
    assert out_png.exists()
    assert len(infos) == 2
