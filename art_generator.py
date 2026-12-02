#!/usr/bin/env python3
"""Backwards-compatible entry point and compatibility wrapper for ASCII Studio v2.0."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

# Ensure src/ is importable when running `python art_generator.py` directly without pip install -e .
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from ascii_studio.config import (  # noqa: E402
    CHARACTER_SETS,
    COLOR_PALETTES,
    ASCIIRenderResult,
    RenderConfig,
)
from ascii_studio.exporters import export_html, export_image, export_text  # noqa: E402
from ascii_studio.renderers import render_image  # noqa: E402


class UltimateASCIIGenerator:
    """Backwards-compatible facade backed by the new `ascii_studio` engine."""

    def __init__(self) -> None:
        self.character_sets = dict(CHARACTER_SETS)
        self.color_palettes = dict(COLOR_PALETTES)
        self.ascii_art: str = ""
        self.colored_ascii_art: str = ""
        self.last_result: Optional[ASCIIRenderResult] = None

    def generate_ultimate_ascii(
        self,
        image_path: str,
        width: int = 120,
        character_set: str = "professional",
        artistic_style: str = "photorealistic",
        color_palette: str = "grayscale",
        enable_color: bool = False,
        clahe_clip_limit: float = 3.0,
        bilateral_d: int = 9,
        unsharp_strength: float = 1.5,
        edge_enhancement: float = 0.15,
        use_s_curve: bool = True,
        crop_to_face: bool = True,
    ) -> Tuple[str, str]:
        cfg = RenderConfig(
            width=width,
            character_set=character_set,
            artistic_style=artistic_style,
            color_mode="palette" if enable_color else "none",
            color_palette=color_palette if color_palette in COLOR_PALETTES else "grayscale",
            clahe_clip_limit=clahe_clip_limit,
            bilateral_d=bilateral_d,
            unsharp_strength=unsharp_strength,
            edge_enhancement=edge_enhancement,
            use_s_curve=use_s_curve,
            crop_to_face=crop_to_face,
        )
        result = render_image(image_path, cfg)
        self.last_result = result
        self.ascii_art = result.text
        self.colored_ascii_art = export_html(result) if enable_color else ""
        return self.ascii_art, self.colored_ascii_art

    def save_ascii_art(self, output_path: str, ascii_art: Optional[str] = None) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if ascii_art is not None:
            out.write_text(ascii_art, encoding="utf-8")
        elif self.last_result is not None:
            export_text(self.last_result, out)
        else:
            out.write_text(self.ascii_art, encoding="utf-8")

    def export_as_image(
        self,
        output_path: str,
        font_size: int = 10,
        bg_color: str = "black",
        text_color: str = "white",
    ) -> None:
        if self.last_result is not None:
            export_image(
                self.last_result,
                output_path,
                font_size=font_size,
                bg_color=bg_color,
                fg_color=text_color,
            )
            return
        if not self.ascii_art:
            raise ValueError("No ASCII art to export")
        res = ASCIIRenderResult(lines=tuple(self.ascii_art.split("\n")))
        export_image(res, output_path, font_size=font_size, bg_color=bg_color, fg_color=text_color)


def main() -> int:
    # Launch Tkinter GUI when invoked without flags (or with --gui);
    # route --web and all CLI flags through ascii_studio.cli.main.
    args = sys.argv[1:]
    if not args or args == ["--gui"]:
        from ascii_studio.gui import launch_gui

        launch_gui()
        return 0

    from ascii_studio.cli import main as cli_main

    return cli_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
