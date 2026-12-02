"""Full-parity CLI for static images, batch folders, animated GIFs, and videos."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Sequence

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
from .exporters import export_ansi, export_html, export_image, export_svg, export_text
from .media import (
    VIDEO_EXTENSIONS,
    export_ascii_gif,
    export_ascii_html_animation,
    export_ascii_video,
    is_animated_media,
    play_ascii_in_terminal,
    render_media_frames,
)
from .renderers import render_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif", ".gif"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ascii-studio",
        description="ASCII Studio — Structure-aware ASCII, Half-Block, Braille & Video/GIF Art",
    )
    parser.add_argument("--cli", action="store_true", help="Run in headless CLI mode")
    parser.add_argument("--web", action="store_true", help="Launch the FastAPI Web UI studio")
    parser.add_argument("--host", default="127.0.0.1", help="Host address for --web server")
    parser.add_argument("--port", type=int, default=8000, help="Port for --web server")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not auto-open browser when launching --web",
    )
    parser.add_argument("--input", "-i", help="Input image, GIF, video, or directory (--batch)")
    parser.add_argument("--output", "-o", help="Output file path (or directory with --batch)")
    parser.add_argument(
        "--batch", action="store_true", help="Process all supported files in folder"
    )

    parser.add_argument("--preset", choices=sorted(PRESETS), help="Start from a curated preset")
    parser.add_argument(
        "--list-presets", action="store_true", help="List available presets and exit"
    )
    parser.add_argument("--save-config", help="Save resolved config to JSON file")
    parser.add_argument("--load-config", help="Load config overrides from JSON file")

    parser.add_argument("--width", "-w", type=int, help="Output width in characters")
    parser.add_argument(
        "--fit-terminal", action="store_true", help="Auto-fit output width to terminal columns"
    )
    parser.add_argument(
        "--mode", "-m", choices=RENDER_MODES, help="Rendering engine mode"
    )
    parser.add_argument(
        "--charset", "-c", choices=sorted(CHARACTER_SETS), help="Character set name"
    )
    parser.add_argument("--custom-chars", help="Custom characters (used with --charset custom)")
    parser.add_argument("--style", "-s", choices=ARTISTIC_STYLES, help="Artistic filter style")

    parser.add_argument("--color", action="store_true", help="Enable colored output")
    parser.add_argument("--color-mode", choices=COLOR_MODES, help="Color mapping mode")
    parser.add_argument("--palette", "-p", choices=sorted(COLOR_PALETTES), help="Color palette")
    parser.add_argument("--hard-palette", action="store_true", help="Use stepped palette bands")

    parser.add_argument("--clahe", type=float, help="CLAHE clip limit (1.0 disables)")
    parser.add_argument("--edge", type=float, help="Canny edge enhancement strength")
    parser.add_argument("--no-s-curve", action="store_true", help="Disable S-curve tone mapping")
    parser.add_argument("--no-face-crop", action="store_true", help="Disable auto face crop")
    parser.add_argument("--dither", action="store_true", help="Enable Floyd-Steinberg dithering")
    parser.add_argument(
        "--invert", action="store_true", help="Invert brightness (light-theme mode)"
    )
    parser.add_argument("--brightness", type=float, help="Brightness offset (-0.5 to 0.5)")
    parser.add_argument("--contrast", type=float, help="Contrast multiplier (e.g. 1.2)")
    parser.add_argument("--gamma", type=float, help="Gamma correction (e.g. 1.2)")
    parser.add_argument("--aspect-ratio", type=float, help="Override glyph aspect ratio")
    parser.add_argument(
        "--no-auto-calibrate", action="store_true", help="Use static density table instead of font"
    )

    parser.add_argument(
        "--format",
        "-f",
        choices=(
            "auto",
            "txt",
            "ansi",
            "html",
            "svg",
            "png",
            "jpg",
            "webp",
            "gif",
            "mp4",
            "avi",
            "html-anim",
        ),
        default="auto",
        help="Output format (auto infers from --output extension)",
    )
    parser.add_argument("--version", action="version", version="%(prog)s 2.0.0")
    parser.add_argument(
        "--font-size", type=int, default=12, help="Font size for image/video export"
    )
    parser.add_argument("--bg", default="#0b0d12", help="Background color hex for exports")
    parser.add_argument(
        "--fg", default="#e8ecf2", help="Foreground color hex for monochrome exports"
    )

    parser.add_argument("--fps", type=float, default=15.0, help="Target FPS for video input")
    parser.add_argument("--max-frames", type=int, help="Cap number of frames for GIF/video")
    parser.add_argument("--play", action="store_true", help="Play animated GIF/video in terminal")
    parser.add_argument(
        "--loops", type=int, default=1, help="Playback loops for --play (0=forever)"
    )
    return parser


def _resolve_config(args: argparse.Namespace) -> RenderConfig:
    base: dict = {}
    if args.preset:
        base.update(PRESETS[args.preset])
    if args.load_config:
        cfg_path = Path(args.load_config)
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Config file must contain a JSON object: {cfg_path}")
        base.update(loaded)

    if args.width is not None:
        base["width"] = args.width
    elif args.fit_terminal:
        cols = shutil.get_terminal_size(fallback=(100, 30)).columns
        base["width"] = max(20, min(300, cols - 2))

    if args.mode is not None:
        base["render_mode"] = args.mode
    if args.charset is not None:
        base["character_set"] = args.charset
    if args.custom_chars is not None:
        base["custom_chars"] = args.custom_chars
    if args.style is not None:
        base["artistic_style"] = args.style

    if args.color_mode is not None:
        base["color_mode"] = args.color_mode
    elif args.color:
        if args.palette is not None:
            base["color_mode"] = "palette"
        elif base.get("color_mode", "none") == "none":
            base["color_mode"] = "true_color"

    if args.palette is not None:
        base["color_palette"] = args.palette
        if args.color_mode is None and not args.color:
            base["color_mode"] = "palette"

    if args.hard_palette:
        base["smooth_palette"] = False
    if args.clahe is not None:
        base["clahe_clip_limit"] = args.clahe
    if args.edge is not None:
        base["edge_enhancement"] = args.edge
    if args.no_s_curve:
        base["use_s_curve"] = False
    if args.no_face_crop:
        base["crop_to_face"] = False
    if args.dither:
        base["dither"] = True
    if args.invert:
        base["invert"] = True
    if args.brightness is not None:
        base["brightness"] = args.brightness
    if args.contrast is not None:
        base["contrast"] = args.contrast
    if args.gamma is not None:
        base["gamma"] = args.gamma
    if args.aspect_ratio is not None:
        base["aspect_ratio"] = args.aspect_ratio
    if args.no_auto_calibrate:
        base["auto_calibrate_font"] = False

    return RenderConfig.from_dict(base)


def _infer_format(fmt: str, output_path: Optional[Path], animated: bool) -> str:
    if fmt != "auto":
        return fmt
    if output_path is None:
        return "ansi"
    ext = output_path.suffix.lower()
    mapping = {
        ".txt": "txt",
        ".ans": "ansi",
        ".html": "html-anim" if animated else "html",
        ".htm": "html-anim" if animated else "html",
        ".svg": "svg",
        ".png": "png",
        ".jpg": "jpg",
        ".jpeg": "jpg",
        ".webp": "webp",
        ".gif": "gif",
        ".mp4": "mp4",
        ".avi": "avi",
    }
    return mapping.get(ext, "txt")


def _export_static(
    result: ASCIIRenderResult,
    fmt: str,
    output_path: Optional[Path],
    cfg: RenderConfig,
    args: argparse.Namespace,
) -> None:
    if fmt in ("gif", "mp4", "avi", "html-anim"):
        raise ValueError(f"Animated format '{fmt}' requires animated GIF or video input")

    if output_path is None:
        if fmt == "txt":
            print(result.text)
        elif fmt == "ansi":
            print(export_ansi(result) if cfg.color_mode != "none" else result.text)
        elif fmt == "html":
            print(export_html(result, bg_hex=args.bg, fg_hex=args.fg))
        elif fmt == "svg":
            print(
                export_svg(
                    result, font_size=args.font_size, bg_hex=args.bg, fg_hex=args.fg
                )
            )
        elif fmt in ("png", "jpg", "webp"):
            raise ValueError(f"Binary format '{fmt}' requires --output / -o")
        else:
            raise ValueError(f"Unsupported output format: '{fmt}'")
        return

    if fmt == "txt":
        export_text(result, output_path)
    elif fmt == "ansi":
        export_ansi(result, output_path)
    elif fmt == "html":
        export_html(result, output_path, bg_hex=args.bg, fg_hex=args.fg)
    elif fmt == "svg":
        export_svg(
            result, output_path, font_size=args.font_size, bg_hex=args.bg, fg_hex=args.fg
        )
    elif fmt in ("png", "jpg", "webp"):
        export_image(
            result,
            output_path,
            font_size=args.font_size,
            bg_color=args.bg,
            fg_color=args.fg,
            image_format=fmt,
        )
    else:
        raise ValueError(f"Unsupported output format: '{fmt}'")


def _process_single_file(
    input_path: Path,
    output_path: Optional[Path],
    cfg: RenderConfig,
    args: argparse.Namespace,
) -> None:
    animated = is_animated_media(input_path)
    if animated:
        fmt = _infer_format(args.format, output_path, animated=True)
        if output_path is None and not args.play and args.format in (
            "gif",
            "mp4",
            "avi",
            "png",
            "jpg",
            "webp",
        ):
            raise ValueError(f"Binary format '{args.format}' requires --output / -o")

        results, durations = render_media_frames(
            input_path,
            config=cfg,
            max_frames=args.max_frames,
            target_fps=args.fps,
        )
        if output_path is None:
            if args.play or args.format in ("auto", "txt", "ansi"):
                play_ascii_in_terminal(
                    results,
                    durations,
                    loops=args.loops,
                    use_ansi_color=(cfg.color_mode != "none"),
                )
            elif fmt in ("html", "html-anim"):
                print(
                    export_ascii_html_animation(
                        results, durations, bg_hex=args.bg, fg_hex=args.fg
                    )
                )
            else:
                _export_static(results[0], fmt, None, cfg, args)
            return

        if args.play:
            play_ascii_in_terminal(
                results,
                durations,
                loops=args.loops,
                use_ansi_color=(cfg.color_mode != "none"),
            )

        if fmt == "gif":
            export_ascii_gif(
                results,
                durations,
                output_path,
                font_size=args.font_size,
                bg_color=args.bg,
                fg_color=args.fg,
            )
            print(f"Saved animated ASCII ({len(results)} frames) -> {output_path}")
        elif fmt in ("mp4", "avi"):
            export_ascii_video(
                results,
                durations,
                output_path,
                font_size=args.font_size,
                bg_color=args.bg,
                fg_color=args.fg,
            )
            print(f"Saved animated ASCII ({len(results)} frames) -> {output_path}")
        elif fmt in ("html", "html-anim"):
            export_ascii_html_animation(
                results,
                durations,
                output_path,
                bg_hex=args.bg,
                fg_hex=args.fg,
            )
            print(f"Saved animated ASCII ({len(results)} frames) -> {output_path}")
        else:
            _export_static(results[0], fmt, output_path, cfg, args)
            print(
                f"Saved {fmt.upper()} frame 0 ({results[0].width}x{results[0].height}) "
                f"-> {output_path}"
            )
        return

    fmt = _infer_format(args.format, output_path, animated=False)
    if fmt in ("gif", "mp4", "avi", "html-anim"):
        raise ValueError(f"Animated format '{fmt}' requires animated GIF or video input")
    if output_path is None and fmt in ("png", "jpg", "webp"):
        raise ValueError(f"Binary format '{fmt}' requires --output / -o")

    result = render_image(input_path, cfg)
    _export_static(result, fmt, output_path, cfg, args)
    if output_path is not None:
        print(
            f"Saved {fmt.upper()} ({result.width}x{result.height}, "
            f"{result.elapsed_ms:.1f}ms) -> {output_path}"
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        for name, data in PRESETS.items():
            print(
                f"{name:20s} -> mode={data['render_mode']}, "
                f"style={data['artistic_style']}, color={data['color_mode']}"
            )
        return 0

    if args.web:
        if args.cli:
            parser.error("--web cannot be combined with --cli")
        if not (1 <= args.port <= 65535):
            parser.error(f"--port must be between 1 and 65535, got {args.port}")
        from .web import launch_web

        launch_web(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    if not args.input:
        parser.error("--input / -i is required in CLI mode")

    try:
        cfg = _resolve_config(args)
        if args.save_config:
            save_path = Path(args.save_config)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

        in_path = Path(args.input)
        if not in_path.exists():
            print(f"Error: Input not found: {in_path}", file=sys.stderr)
            return 1

        if args.batch or in_path.is_dir():
            if not in_path.is_dir():
                print("Error: --batch requires --input to be a directory", file=sys.stderr)
                return 1
            out_dir = Path(args.output) if args.output else in_path / "ascii_out"
            out_dir.mkdir(parents=True, exist_ok=True)
            supported = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
            files: List[Path] = sorted(
                p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in supported
            )
            if not files:
                print(f"No supported media files found in {in_path}", file=sys.stderr)
                return 1
            ext_map = {
                "auto": ".txt",
                "txt": ".txt",
                "ansi": ".ans",
                "html": ".html",
                "html-anim": ".html",
                "svg": ".svg",
                "png": ".png",
                "jpg": ".jpg",
                "webp": ".webp",
                "gif": ".gif",
                "mp4": ".mp4",
                "avi": ".avi",
            }
            out_ext = ext_map.get(args.format, ".txt")
            for f in files:
                target_ext = (
                    ".gif" if (args.format == "auto" and is_animated_media(f)) else out_ext
                )
                _process_single_file(f, out_dir / f"{f.stem}{target_ext}", cfg, args)
            return 0

        out_path = Path(args.output) if args.output else None
        _process_single_file(in_path, out_path, cfg, args)
        return 0
    except (ValueError, json.JSONDecodeError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
