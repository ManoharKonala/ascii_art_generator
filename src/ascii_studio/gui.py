"""Thread-safe Tkinter Studio GUI for images, animated GIFs, and videos."""

from __future__ import annotations

import json
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageTk

from .config import (
    ARTISTIC_STYLES,
    CHARACTER_SETS,
    COLOR_MODES,
    COLOR_PALETTES,
    PRESETS,
    RENDER_MODES,
    ASCIIRenderResult,
    RenderConfig,
)
from .exporters import (
    _iter_color_runs,
    export_ansi,
    export_html,
    export_image,
    export_svg,
    export_text,
)
from .media import (
    export_ascii_gif,
    export_ascii_html_animation,
    export_ascii_video,
    is_animated_media,
    render_media_frames,
)
from .pipeline import load_image_rgb
from .renderers import render_image


class UltimateASCIIGUI:
    """Debounced, thread-safe ASCII Studio GUI with animated media playback."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("ASCII Studio v2.0 — Structure-Aware & Animated ASCII Engine")
        self.root.geometry("1580x960")

        self.current_path: Optional[Path] = None
        self.current_result: Optional[ASCIIRenderResult] = None
        self.anim_results: List[ASCIIRenderResult] = []
        self.anim_durations: List[int] = []
        self.anim_index: int = 0
        self.anim_playing: bool = False
        self._anim_after_id: Optional[str] = None

        self._debounce_after_id: Optional[str] = None
        self._poll_after_id: Optional[str] = None
        self._render_seq: int = 0
        self._active_workers: int = 0
        self._result_queue: queue.SimpleQueue[
            Tuple[int, Path, RenderConfig, Optional[Dict[str, Any]], Optional[Exception]]
        ] = queue.SimpleQueue()
        self._configured_tags: set[str] = set()
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._destroyed: bool = False
        self._extra_config_fields: Dict[str, Any] = {}

        self._init_variables()
        self._build_ui()
        self.root.bind("<Destroy>", self._on_destroy)

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self.root:
            self._destroyed = True
            self._stop_animation()
            for after_attr in ("_debounce_after_id", "_poll_after_id"):
                aid = getattr(self, after_attr, None)
                if aid is not None:
                    try:
                        self.root.after_cancel(aid)
                    except (tk.TclError, RuntimeError):
                        pass
                    setattr(self, after_attr, None)

    def _is_alive(self) -> bool:
        if self._destroyed:
            return False
        try:
            return bool(self.root.winfo_exists())
        except (tk.TclError, RuntimeError):
            return False

    def _init_variables(self) -> None:
        defaults = RenderConfig()
        self._extra_config_fields = {
            "bilateral_d": defaults.bilateral_d,
            "unsharp_strength": defaults.unsharp_strength,
            "directional_threshold": defaults.directional_threshold,
            "aspect_ratio": defaults.aspect_ratio,
            "auto_calibrate_font": defaults.auto_calibrate_font,
            "font_path": defaults.font_path,
        }
        self.preset_var = tk.StringVar(value="portrait")
        self.mode_var = tk.StringVar(value="directional")
        self.char_set_var = tk.StringVar(value="professional")
        self.custom_chars_var = tk.StringVar(value="@#%*+=-:. ")
        self.style_var = tk.StringVar(value="photorealistic")

        self.color_mode_var = tk.StringVar(value="none")
        self.palette_var = tk.StringVar(value="rainbow")
        self.smooth_palette_var = tk.BooleanVar(value=True)

        self.width_var = tk.IntVar(value=120)
        self.clahe_var = tk.DoubleVar(value=3.0)
        self.edge_var = tk.DoubleVar(value=0.15)
        self.brightness_var = tk.DoubleVar(value=0.0)
        self.contrast_var = tk.DoubleVar(value=1.0)
        self.gamma_var = tk.DoubleVar(value=1.0)

        self.s_curve_var = tk.BooleanVar(value=True)
        self.dither_var = tk.BooleanVar(value=False)
        self.crop_face_var = tk.BooleanVar(value=True)
        self.invert_var = tk.BooleanVar(value=False)

        self.zoom_var = tk.IntVar(value=7)
        self.show_source_var = tk.BooleanVar(value=True)
        self.max_frames_var = tk.IntVar(value=60)
        self.fps_var = tk.DoubleVar(value=12.0)

        self.status_var = tk.StringVar(value="Ready — Open an image, animated GIF, or video.")
        self.metrics_var = tk.StringVar(value="No render yet")

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        # Scrollable left control rail
        sidebar_container = ttk.Frame(main, width=320)
        sidebar_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        sidebar_container.pack_propagate(False)

        canvas = tk.Canvas(sidebar_container, highlightthickness=0, width=300)
        v_scroll = ttk.Scrollbar(sidebar_container, orient=tk.VERTICAL, command=canvas.yview)
        controls = ttk.Frame(canvas, padding=6)
        controls.bind(
            "<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=controls, anchor="nw", width=298)
        canvas.configure(yscrollcommand=v_scroll.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # Source + Presets
        ttk.Button(controls, text="Open Image / GIF / Video", command=self.select_media).pack(
            fill=tk.X, pady=(0, 6)
        )

        preset_row = ttk.Frame(controls)
        preset_row.pack(fill=tk.X, pady=2)
        ttk.Label(preset_row, text="Preset:").pack(side=tk.LEFT)
        preset_cb = ttk.Combobox(
            preset_row,
            textvariable=self.preset_var,
            values=list(PRESETS.keys()),
            state="readonly",
        )
        preset_cb.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(6, 0))
        preset_cb.bind("<<ComboboxSelected>>", self.apply_selected_preset)

        # Rendering controls
        render_box = ttk.LabelFrame(controls, text="Rendering Engine", padding=6)
        render_box.pack(fill=tk.X, pady=6)

        self._add_combo(render_box, "Render Mode:", self.mode_var, RENDER_MODES)
        self._add_combo(
            render_box, "Character Set:", self.char_set_var, tuple(CHARACTER_SETS.keys())
        )
        ttk.Label(render_box, text="Custom Characters:").pack(anchor=tk.W, pady=(4, 0))
        custom_entry = ttk.Entry(render_box, textvariable=self.custom_chars_var)
        custom_entry.pack(fill=tk.X, pady=2)
        custom_entry.bind("<KeyRelease>", self.schedule_render)

        self._add_combo(render_box, "Artistic Style:", self.style_var, ARTISTIC_STYLES)
        self._add_slider(render_box, "Width (cols):", self.width_var, 24, 260, is_int=True)

        # Color controls
        color_box = ttk.LabelFrame(controls, text="Color & Theme", padding=6)
        color_box.pack(fill=tk.X, pady=6)
        self._add_combo(color_box, "Color Mode:", self.color_mode_var, COLOR_MODES)
        self._add_combo(
            color_box, "Palette:", self.palette_var, tuple(COLOR_PALETTES.keys())
        )
        ttk.Checkbutton(
            color_box,
            text="Smooth Palette Gradient",
            variable=self.smooth_palette_var,
            command=self.schedule_render,
        ).pack(anchor=tk.W, pady=2)
        ttk.Checkbutton(
            color_box,
            text="Invert Brightness (Light Theme)",
            variable=self.invert_var,
            command=self.schedule_render,
        ).pack(anchor=tk.W, pady=2)

        # Tone & Detail controls
        tone_box = ttk.LabelFrame(controls, text="Detail & Tone", padding=6)
        tone_box.pack(fill=tk.X, pady=6)
        self._add_slider(tone_box, "CLAHE Detail:", self.clahe_var, 1.0, 8.0)
        self._add_slider(tone_box, "Edge Boost:", self.edge_var, 0.0, 0.5)
        self._add_slider(tone_box, "Brightness:", self.brightness_var, -0.4, 0.4)
        self._add_slider(tone_box, "Contrast:", self.contrast_var, 0.5, 2.0)
        self._add_slider(tone_box, "Gamma:", self.gamma_var, 0.4, 2.5)

        for label, var in (
            ("S-Curve Mid-Tone", self.s_curve_var),
            ("Floyd-Steinberg Dither", self.dither_var),
            ("Auto-Crop to Face", self.crop_face_var),
        ):
            ttk.Checkbutton(
                tone_box, text=label, variable=var, command=self.schedule_render
            ).pack(anchor=tk.W, pady=1)

        # Animation controls
        anim_box = ttk.LabelFrame(controls, text="GIF / Video Options", padding=6)
        anim_box.pack(fill=tk.X, pady=6)
        self._add_slider(anim_box, "Target FPS:", self.fps_var, 4.0, 30.0)
        self._add_slider(anim_box, "Max Frames:", self.max_frames_var, 10, 240, is_int=True)
        anim_btns = ttk.Frame(anim_box)
        anim_btns.pack(fill=tk.X, pady=2)
        ttk.Button(anim_btns, text="Play / Pause", command=self.toggle_animation).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2)
        )
        ttk.Button(anim_btns, text="Re-render", command=self.schedule_render).pack(
            side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0)
        )

        # Actions & Exports
        action_box = ttk.LabelFrame(controls, text="Export & Presets", padding=6)
        action_box.pack(fill=tk.X, pady=6)
        ttk.Button(action_box, text="Copy Text to Clipboard", command=self.copy_to_clipboard).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(
            action_box,
            text="Export (TXT / HTML / SVG / PNG / GIF / MP4)",
            command=self.export_any,
        ).pack(fill=tk.X, pady=2)
        cfg_btns = ttk.Frame(action_box)
        cfg_btns.pack(fill=tk.X, pady=2)
        ttk.Button(cfg_btns, text="Save Preset", command=self.save_json_preset).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2)
        )
        ttk.Button(cfg_btns, text="Load Preset", command=self.load_json_preset).pack(
            side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0)
        )

        # Right workspace: Toolbar + Optional Source Thumb + ASCII Preview
        right = ttk.Frame(main)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        toolbar = ttk.Frame(right)
        toolbar.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(toolbar, textvariable=self.metrics_var, font=("Consolas", 9, "bold")).pack(
            side=tk.LEFT
        )
        ttk.Checkbutton(
            toolbar,
            text="Show Source Preview",
            variable=self.show_source_var,
            command=self._toggle_source_panel,
        ).pack(side=tk.RIGHT, padx=(8, 0))
        zoom_scale = ttk.Scale(
            toolbar,
            from_=4,
            to=16,
            variable=self.zoom_var,
            orient=tk.HORIZONTAL,
            length=120,
            command=self._on_zoom_change,
        )
        zoom_scale.pack(side=tk.RIGHT, padx=6)
        ttk.Label(toolbar, text="Zoom:").pack(side=tk.RIGHT)

        self.pane = ttk.PanedWindow(right, orient=tk.HORIZONTAL)
        self.pane.pack(fill=tk.BOTH, expand=True)

        self.source_frame = ttk.LabelFrame(self.pane, text="Source Image", padding=6)
        self.source_label = ttk.Label(self.source_frame, text="No image loaded", anchor=tk.CENTER)
        self.source_label.pack(fill=tk.BOTH, expand=True)
        self.pane.add(self.source_frame, weight=1)

        preview_frame = ttk.LabelFrame(self.pane, text="ASCII Output", padding=6)
        self.text_widget = tk.Text(
            preview_frame,
            font=("Consolas", self.zoom_var.get()),
            wrap=tk.NONE,
            bg="#0b0d12",
            fg="#e8ecf2",
            insertbackground="#e8ecf2",
            borderwidth=0,
            state=tk.DISABLED,
        )
        v_sb = ttk.Scrollbar(preview_frame, orient=tk.VERTICAL, command=self.text_widget.yview)
        h_sb = ttk.Scrollbar(preview_frame, orient=tk.HORIZONTAL, command=self.text_widget.xview)
        self.text_widget.configure(yscrollcommand=v_sb.set, xscrollcommand=h_sb.set)
        v_sb.pack(side=tk.RIGHT, fill=tk.Y)
        h_sb.pack(side=tk.BOTTOM, fill=tk.X)
        self.text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.pane.add(preview_frame, weight=3)

        status_bar = ttk.Label(
            self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _add_combo(
        self, parent: tk.Widget, label: str, var: tk.StringVar, values: Tuple[str, ...]
    ) -> ttk.Combobox:
        ttk.Label(parent, text=label).pack(anchor=tk.W, pady=(4, 0))
        cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly")
        cb.pack(fill=tk.X, pady=2)
        cb.bind("<<ComboboxSelected>>", self.schedule_render)
        return cb

    def _add_slider(
        self,
        parent: tk.Widget,
        label: str,
        var: tk.Variable,
        lo: float,
        hi: float,
        is_int: bool = False,
    ) -> None:
        header = ttk.Frame(parent)
        header.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(header, text=label).pack(side=tk.LEFT)
        val_lbl = ttk.Label(header, width=6, anchor=tk.E)
        val_lbl.pack(side=tk.RIGHT)

        def _sync_label(*_args: object) -> None:
            v = var.get()
            val_lbl.configure(text=f"{int(round(v))}" if is_int else f"{float(v):.2f}")

        _sync_label()

        def _on_move(_val: str) -> None:
            if is_int:
                var.set(int(round(float(_val))))
            _sync_label()
            self.schedule_render()

        ttk.Scale(
            parent, from_=lo, to=hi, variable=var, orient=tk.HORIZONTAL, command=_on_move
        ).pack(fill=tk.X, pady=1)

    def _build_config(self) -> RenderConfig:
        return RenderConfig(
            width=int(self.width_var.get()),
            character_set=self.char_set_var.get(),
            custom_chars=self.custom_chars_var.get(),
            render_mode=self.mode_var.get(),
            artistic_style=self.style_var.get(),
            color_mode=self.color_mode_var.get(),
            color_palette=self.palette_var.get(),
            smooth_palette=bool(self.smooth_palette_var.get()),
            clahe_clip_limit=float(self.clahe_var.get()),
            edge_enhancement=float(self.edge_var.get()),
            brightness=float(self.brightness_var.get()),
            contrast=float(self.contrast_var.get()),
            gamma=float(self.gamma_var.get()),
            use_s_curve=bool(self.s_curve_var.get()),
            dither=bool(self.dither_var.get()),
            crop_to_face=bool(self.crop_face_var.get()),
            invert=bool(self.invert_var.get()),
            **self._extra_config_fields,
        )

    def _apply_config_to_vars(self, cfg: RenderConfig) -> None:
        self.mode_var.set(cfg.render_mode)
        self.char_set_var.set(cfg.character_set)
        self.custom_chars_var.set(cfg.custom_chars)
        self.style_var.set(cfg.artistic_style)
        self.color_mode_var.set(cfg.color_mode)
        self.palette_var.set(cfg.color_palette)
        self.smooth_palette_var.set(cfg.smooth_palette)
        self.width_var.set(cfg.width)
        self.clahe_var.set(cfg.clahe_clip_limit)
        self.edge_var.set(cfg.edge_enhancement)
        self.brightness_var.set(cfg.brightness)
        self.contrast_var.set(cfg.contrast)
        self.gamma_var.set(cfg.gamma)
        self.s_curve_var.set(cfg.use_s_curve)
        self.dither_var.set(cfg.dither)
        self.crop_face_var.set(cfg.crop_to_face)
        self.invert_var.set(cfg.invert)
        self._extra_config_fields = {
            "bilateral_d": cfg.bilateral_d,
            "unsharp_strength": cfg.unsharp_strength,
            "directional_threshold": cfg.directional_threshold,
            "aspect_ratio": cfg.aspect_ratio,
            "auto_calibrate_font": cfg.auto_calibrate_font,
            "font_path": cfg.font_path,
        }

    def apply_selected_preset(self, _event: object = None) -> None:
        cfg = RenderConfig.from_preset(self.preset_var.get())
        self._apply_config_to_vars(cfg)
        self.schedule_render()

    def _on_zoom_change(self, _val: str) -> None:
        size = max(4, int(round(float(_val))))
        self.zoom_var.set(size)
        if self._is_alive():
            self.text_widget.configure(font=("Consolas", size))

    def _toggle_source_panel(self) -> None:
        panes = self.pane.panes()
        src_id = str(self.source_frame)
        if self.show_source_var.get() and src_id not in panes:
            self.pane.insert(0, self.source_frame, weight=1)
            if self.current_path is not None:
                face_box = self.current_result.face_box if self.current_result else None
                self._update_source_preview(self.current_path, face_box)
        elif not self.show_source_var.get() and src_id in panes:
            self.pane.forget(self.source_frame)

    def select_media(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select Image, GIF, or Video",
            filetypes=[
                (
                    "Media files",
                    "*.jpg *.jpeg *.png *.bmp *.webp *.tiff *.gif *.mp4 *.avi *.mov *.mkv *.webm",
                ),
                ("All files", "*.*"),
            ],
        )
        if not file_path:
            return
        self.current_path = Path(file_path)
        self.status_var.set(f"Loaded: {self.current_path.name}")
        self.schedule_render(immediate=True)

    def schedule_render(self, _event: object = None, immediate: bool = False) -> None:
        if not self._is_alive() or self.current_path is None:
            return
        try:
            if self._debounce_after_id is not None:
                self.root.after_cancel(self._debounce_after_id)
                self._debounce_after_id = None
            delay = 10 if immediate else 130
            self._debounce_after_id = self.root.after(delay, self._dispatch_render)
        except (tk.TclError, RuntimeError):
            self._debounce_after_id = None

    def _schedule_queue_poll(self) -> None:
        if self._poll_after_id is not None or not self._is_alive():
            return
        try:
            self._poll_after_id = self.root.after(15, self._poll_render_queue)
        except (tk.TclError, RuntimeError):
            self._poll_after_id = None

    def _poll_render_queue(self) -> None:
        self._poll_after_id = None
        if not self._is_alive():
            return
        while True:
            try:
                seq, path, cfg, payload, error = self._result_queue.get_nowait()
            except queue.Empty:
                break
            self._active_workers = max(0, self._active_workers - 1)
            self._on_render_complete(seq, path, cfg, payload, error)
        if self._active_workers > 0 and self._is_alive():
            self._schedule_queue_poll()

    def _dispatch_render(self) -> None:
        self._debounce_after_id = None
        if not self._is_alive() or self.current_path is None:
            return
        self._stop_animation()

        self._render_seq += 1
        self._active_workers += 1
        seq = self._render_seq
        path = self.current_path
        cfg = self._build_config()
        max_frames = int(self.max_frames_var.get())
        target_fps = float(self.fps_var.get())
        self.status_var.set(f"Rendering {path.name}...")
        self._schedule_queue_poll()

        def _worker() -> None:
            try:
                if is_animated_media(path):
                    frames, durations = render_media_frames(
                        path, config=cfg, max_frames=max_frames, target_fps=target_fps
                    )
                    payload: Dict[str, object] = {
                        "animated": True,
                        "frames": frames,
                        "durations": durations,
                    }
                else:
                    res = render_image(path, cfg)
                    payload = {"animated": False, "result": res}
                self._result_queue.put((seq, path, cfg, payload, None))
            except Exception as exc:  # noqa: BLE001
                self._result_queue.put((seq, path, cfg, None, exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_render_complete(
        self,
        seq: int,
        path: Path,
        cfg: RenderConfig,
        payload: Optional[Dict[str, object]],
        error: Optional[Exception],
    ) -> None:
        # Discard stale results from superseded slider moves or destroyed window
        if not self._is_alive() or seq != self._render_seq:
            return
        if error is not None:
            self.status_var.set(f"Render error: {error}")
            messagebox.showerror("Render Error", str(error))
            return
        assert payload is not None

        bg = "#f8fafc" if cfg.invert else "#0b0d12"
        fg = "#0f172a" if cfg.invert else "#e8ecf2"
        self.text_widget.configure(bg=bg, fg=fg, insertbackground=fg)

        if payload["animated"]:
            self.anim_results = payload["frames"]  # type: ignore[assignment]
            self.anim_durations = payload["durations"]  # type: ignore[assignment]
            self.anim_index = 0
            self.current_result = self.anim_results[0]
            self._display_result(self.current_result)
            self._update_source_preview(path, self.current_result.face_box)
            self.anim_playing = True
            self._tick_animation()
            self.status_var.set(f"Playing {len(self.anim_results)} frames from {path.name}")
        else:
            self.anim_results = []
            self.anim_durations = []
            res = payload["result"]  # type: ignore[assignment]
            self.current_result = res
            self._display_result(res)
            self._update_source_preview(path, res.face_box)
            self.status_var.set(f"Rendered {path.name} in {res.elapsed_ms:.1f} ms")

    def _display_result(self, result: ASCIIRenderResult) -> None:
        if not self._is_alive():
            return
        self.text_widget.configure(state=tk.NORMAL)
        try:
            self.text_widget.delete("1.0", tk.END)
            used_tags: set[str] = set()
            if result.fg_rgb is None and result.bg_rgb is None:
                self.text_widget.insert("1.0", result.text)
            else:
                for y, line in enumerate(result.lines):
                    for fg, bg, run_text in _iter_color_runs(
                        line, y, result.fg_rgb, result.bg_rgb
                    ):
                        tag_parts: List[str] = []
                        cfg_kwargs: Dict[str, str] = {}
                        if fg is not None:
                            hx = f"#{fg[0]:02x}{fg[1]:02x}{fg[2]:02x}"
                            tag_parts.append(f"f{hx[1:]}")
                            cfg_kwargs["foreground"] = hx
                        if bg is not None:
                            hx = f"#{bg[0]:02x}{bg[1]:02x}{bg[2]:02x}"
                            tag_parts.append(f"b{hx[1:]}")
                            cfg_kwargs["background"] = hx
                        tag = "_".join(tag_parts)
                        if tag:
                            used_tags.add(tag)
                            if tag not in self._configured_tags:
                                self.text_widget.tag_configure(tag, **cfg_kwargs)
                                self._configured_tags.add(tag)
                        self.text_widget.insert(tk.END, run_text, tag if tag else ())
                    if y < len(result.lines) - 1:
                        self.text_widget.insert(tk.END, "\n")

            stale = self._configured_tags - used_tags
            if stale:
                stale_list = list(stale)
                for idx in range(0, len(stale_list), 500):
                    self.text_widget.tag_delete(*stale_list[idx : idx + 500])
                self._configured_tags -= stale
        finally:
            if self._is_alive():
                self.text_widget.configure(state=tk.DISABLED)

        anim_info = (
            f" | Frame {self.anim_index + 1}/{len(self.anim_results)}"
            if self.anim_results
            else ""
        )
        self.metrics_var.set(
            f"{result.width}x{result.height} | mode={result.mode} | "
            f"{result.elapsed_ms:.1f} ms{anim_info}"
        )

    def _update_source_preview(
        self, path: Path, face_box: Optional[Tuple[int, int, int, int]]
    ) -> None:
        if not self.show_source_var.get() or is_animated_media(path):
            if is_animated_media(path):
                self.source_label.configure(image="", text=f"Animated Media:\n{path.name}")
            return
        try:
            rgb = load_image_rgb(path)
            pil = Image.fromarray(rgb)
            if face_box is not None:
                draw = ImageDraw.Draw(pil)
                x, y, w, h = face_box
                draw.rectangle(
                    [x, y, x + w, y + h], outline="#22c55e", width=max(2, pil.width // 180)
                )
            pil.thumbnail((360, 420), Image.Resampling.LANCZOS)
            self._preview_photo = ImageTk.PhotoImage(pil)
            self.source_label.configure(image=self._preview_photo, text="")
        except Exception:
            pass

    def _tick_animation(self) -> None:
        if not self._is_alive() or not self.anim_playing or not self.anim_results:
            return
        self.current_result = self.anim_results[self.anim_index]
        self._display_result(self.current_result)
        delay = max(20, self.anim_durations[self.anim_index])
        self.anim_index = (self.anim_index + 1) % len(self.anim_results)
        try:
            self._anim_after_id = self.root.after(delay, self._tick_animation)
        except (tk.TclError, RuntimeError):
            self.anim_playing = False
            self._anim_after_id = None

    def _stop_animation(self) -> None:
        self.anim_playing = False
        if self._anim_after_id is not None:
            try:
                self.root.after_cancel(self._anim_after_id)
            except (tk.TclError, RuntimeError):
                pass
            self._anim_after_id = None

    def toggle_animation(self) -> None:
        if not self.anim_results:
            return
        if self.anim_playing:
            self._stop_animation()
        else:
            self.anim_playing = True
            self._tick_animation()

    def copy_to_clipboard(self) -> None:
        if self.current_result is None:
            messagebox.showwarning("Warning", "Nothing rendered yet!")
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self.current_result.text)
        self.status_var.set("Copied plain ASCII text to clipboard!")

    def export_any(self) -> None:
        if self.current_result is None:
            messagebox.showwarning("Warning", "Nothing rendered yet!")
            return

        is_anim = bool(self.anim_results)
        filetypes = [
            ("Text", "*.txt"),
            ("HTML", "*.html"),
            ("SVG Vector", "*.svg"),
            ("PNG Image", "*.png"),
            ("ANSI Terminal", "*.ans"),
        ]
        if is_anim:
            filetypes = [
                ("Animated GIF", "*.gif"),
                ("MP4 Video", "*.mp4"),
                ("Animated HTML Player", "*.html"),
            ] + filetypes

        file_path = filedialog.asksaveasfilename(
            title="Export ASCII Art",
            defaultextension=".gif" if is_anim else ".html",
            filetypes=filetypes,
        )
        if not file_path:
            return

        out = Path(file_path)
        ext = out.suffix.lower()
        bg = "#f8fafc" if self.invert_var.get() else "#0b0d12"
        fg = "#0f172a" if self.invert_var.get() else "#e8ecf2"

        try:
            if is_anim and ext == ".gif":
                export_ascii_gif(
                    self.anim_results, self.anim_durations, out, bg_color=bg, fg_color=fg
                )
            elif is_anim and ext in (".mp4", ".avi"):
                export_ascii_video(
                    self.anim_results, self.anim_durations, out, bg_color=bg, fg_color=fg
                )
            elif is_anim and ext in (".html", ".htm"):
                export_ascii_html_animation(
                    self.anim_results, self.anim_durations, out, bg_hex=bg, fg_hex=fg
                )
            elif ext == ".html" or ext == ".htm":
                export_html(self.current_result, out, bg_hex=bg, fg_hex=fg)
            elif ext == ".svg":
                export_svg(self.current_result, out, bg_hex=bg, fg_hex=fg)
            elif ext in (".png", ".jpg", ".jpeg", ".webp"):
                export_image(self.current_result, out, bg_color=bg, fg_color=fg)
            elif ext == ".ans":
                export_ansi(self.current_result, out)
            else:
                export_text(self.current_result, out)

            self.status_var.set(f"Exported -> {out.name}")
            messagebox.showinfo("Export Complete", f"Saved to:\n{out}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Export Error", str(exc))

    def save_json_preset(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save Preset JSON", defaultextension=".json", filetypes=[("JSON", "*.json")]
        )
        if not path:
            return
        try:
            out = Path(path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(self._build_config().to_dict(), indent=2), encoding="utf-8")
            self.status_var.set(f"Saved preset -> {out.name}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Save Preset Error", str(exc))

    def load_json_preset(self) -> None:
        path = filedialog.askopenfilename(
            title="Load Preset JSON", filetypes=[("JSON", "*.json")]
        )
        if not path:
            return
        try:
            loaded = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("Preset file must contain a JSON object")
            cfg = RenderConfig.from_dict(loaded)
            self._apply_config_to_vars(cfg)
            self.schedule_render()
            self.status_var.set(f"Loaded preset <- {Path(path).name}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Load Preset Error", str(exc))


def launch_gui() -> None:
    root = tk.Tk()
    UltimateASCIIGUI(root)
    root.mainloop()
