"""FastAPI + self-contained SPA Web UI sharing the `ascii_studio` core engine."""

from __future__ import annotations

import argparse
import io
import json
import re
import tempfile
import threading
import webbrowser
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile as StarletteUploadFile

from . import config, exporters, media, pipeline, renderers
from ._ui_fx import UI_FX_CSS, UI_FX_JS
from ._ui_help import UI_HELP_CSS, UI_HELP_JS
from ._ui_live import UI_LIVE_CSS, UI_LIVE_JS
from ._ui_plus import UI_PLUS_CSS, UI_PLUS_JS
from ._ui_pro import UI_PRO_CSS, UI_PRO_JS

_MAX_UPLOAD_BYTES = 50 * 1024 * 1024
_STATIC_FORMATS: Tuple[str, ...] = ("txt", "ansi", "html", "svg", "png", "jpg", "webp")
_ANIMATED_FORMATS: Tuple[str, ...] = ("gif", "html-anim", "mp4", "avi")
_ALL_EXPORT_FORMATS: Tuple[str, ...] = _STATIC_FORMATS + _ANIMATED_FORMATS
_FORMAT_ALIASES: Dict[str, str] = {"jpeg": "jpg", "ans": "ansi", "htm": "html"}

_BOOL_FIELDS = {
    "use_s_curve",
    "dither",
    "crop_to_face",
    "invert",
    "auto_calibrate_font",
    "smooth_palette",
}
_INT_FIELDS = {"width", "bilateral_d"}
_FLOAT_FIELDS = {
    "clahe_clip_limit",
    "unsharp_strength",
    "edge_enhancement",
    "directional_threshold",
    "brightness",
    "contrast",
    "gamma",
    "aspect_ratio",
}
_OPTIONAL_STR_FIELDS = {"font_path"}
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

_RENDER_LOCK = threading.Lock()


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value in (0, 1):
            return bool(value)
        raise HTTPException(
            status_code=422, detail=f"Invalid boolean for '{field_name}': {value!r}"
        )
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1", "yes", "on"):
            return True
        if norm in ("false", "0", "no", "off"):
            return False
    raise HTTPException(status_code=422, detail=f"Invalid boolean for '{field_name}': {value!r}")


def _parse_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise HTTPException(
            status_code=422, detail=f"Invalid integer for '{field_name}': {value!r}"
        )
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid integer for '{field_name}': {value!r}"
            ) from exc
    raise HTTPException(status_code=422, detail=f"Invalid integer for '{field_name}': {value!r}")


def _parse_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise HTTPException(
            status_code=422, detail=f"Invalid number for '{field_name}': {value!r}"
        )
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError as exc:
            raise HTTPException(
                status_code=422, detail=f"Invalid number for '{field_name}': {value!r}"
            ) from exc
    raise HTTPException(status_code=422, detail=f"Invalid number for '{field_name}': {value!r}")


def _normalize_config_field(field_name: str, raw_val: Any) -> Any:
    if field_name in _BOOL_FIELDS:
        return _parse_bool(raw_val, field_name)
    if field_name in _INT_FIELDS:
        return _parse_int(raw_val, field_name)
    if field_name in _FLOAT_FIELDS:
        if field_name == "aspect_ratio":
            if raw_val is None:
                return None
            if isinstance(raw_val, str) and raw_val.strip().lower() in ("", "none", "null"):
                return None
        return _parse_float(raw_val, field_name)
    if field_name in _OPTIONAL_STR_FIELDS:
        if raw_val is None:
            return None
        if not isinstance(raw_val, str):
            raise HTTPException(
                status_code=422, detail=f"Invalid string for '{field_name}': {raw_val!r}"
            )
        text = raw_val.strip()
        return text if text else None
    if raw_val is None:
        raise HTTPException(status_code=422, detail=f"'{field_name}' cannot be null")
    if not isinstance(raw_val, str):
        raise HTTPException(
            status_code=422, detail=f"Invalid string for '{field_name}': {raw_val!r}"
        )
    return raw_val


def _parse_render_config(fields: Mapping[str, Any]) -> config.RenderConfig:
    merged: Dict[str, Any] = {}
    valid_fields = set(config.RenderConfig.__dataclass_fields__)

    preset_raw = fields.get("preset")
    if preset_raw is not None and str(preset_raw).strip():
        preset_name = str(preset_raw).strip()
        if preset_name not in config.PRESETS:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown preset '{preset_name}'. Valid: {sorted(config.PRESETS)}",
            )
        merged.update(config.PRESETS[preset_name])

    cfg_json_raw = fields.get("config_json")
    if cfg_json_raw is not None and str(cfg_json_raw).strip():
        if isinstance(cfg_json_raw, Mapping):
            loaded = dict(cfg_json_raw)
        else:
            try:
                loaded = json.loads(str(cfg_json_raw))
            except json.JSONDecodeError as exc:
                raise HTTPException(
                    status_code=422, detail=f"Invalid config_json: {exc}"
                ) from exc
            if not isinstance(loaded, dict):
                raise HTTPException(
                    status_code=422, detail="config_json must decode to a JSON object"
                )
        for key, raw_val in loaded.items():
            if key in valid_fields:
                merged[key] = _normalize_config_field(key, raw_val)

    for key in valid_fields:
        if key not in fields:
            continue
        merged[key] = _normalize_config_field(key, fields[key])

    try:
        return config.RenderConfig.from_dict(merged)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _parse_bounded_int(
    fields: Mapping[str, Any], name: str, default: int, lo: int, hi: int
) -> int:
    raw = fields.get(name)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    val = _parse_int(raw, name)
    if val < lo or val > hi:
        raise HTTPException(
            status_code=422, detail=f"{name} must be between {lo} and {hi}, got {val}"
        )
    return val


def _parse_bounded_float(
    fields: Mapping[str, Any], name: str, default: float, lo: float, hi: float
) -> float:
    raw = fields.get(name)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    val = _parse_float(raw, name)
    if not (lo <= val <= hi):
        raise HTTPException(
            status_code=422, detail=f"{name} must be between {lo} and {hi}, got {val}"
        )
    return val


def _looks_like_video(raw_bytes: bytes, suffix: str, content_type: str) -> bool:
    if suffix in media.VIDEO_EXTENSIONS:
        return True
    if content_type.lower().startswith("video/"):
        return True
    if len(raw_bytes) >= 12 and raw_bytes[4:8] == b"ftyp":
        return True
    if len(raw_bytes) >= 4 and raw_bytes[:4] == b"\x1a\x45\xdf\xa3":
        return True
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"AVI ":
        return True
    return False


def _looks_like_gif(raw_bytes: bytes, suffix: str, content_type: str) -> bool:
    if suffix in media.GIF_EXTENSIONS:
        return True
    if content_type.lower() == "image/gif":
        return True
    return raw_bytes[:6] in (b"GIF87a", b"GIF89a")


async def _extract_request_payload(
    request: Request,
) -> Tuple[Dict[str, Any], Optional[bytes], str, str]:
    content_type = request.headers.get("content-type", "").lower()
    fields: Dict[str, Any] = {}
    raw_bytes: Optional[bytes] = None
    filename = ""
    upload_ct = ""

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object")
        fields = dict(body)
        return fields, None, "", ""

    try:
        form = await request.form()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid form payload: {exc}") from exc

    for key, val in form.multi_items():
        if key == "file" and isinstance(val, StarletteUploadFile):
            filename = val.filename or ""
            upload_ct = val.content_type or ""
            chunks: List[bytes] = []
            total = 0
            try:
                while True:
                    chunk = await val.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > _MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                f"Uploaded file exceeds "
                                f"{_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"
                            ),
                        )
                    chunks.append(chunk)
                raw_bytes = b"".join(chunks)
            finally:
                await val.close()
        elif not isinstance(val, StarletteUploadFile):
            fields[key] = val

    return fields, raw_bytes, filename, upload_ct


def _render_single_frame(rgb: Any, cfg: config.RenderConfig) -> config.ASCIIRenderResult:
    try:
        with _RENDER_LOCK:
            return renderers.render_image(rgb, cfg)
    except (ValueError, RuntimeError, OSError, cv2.error) as exc:
        raise HTTPException(
            status_code=422, detail=f"Failed to render image with current config: {exc}"
        ) from exc


def _render_from_source(
    raw_bytes: Optional[bytes],
    filename: str,
    upload_ct: str,
    sample_name: str,
    sample_width: int,
    sample_height: int,
    cfg: config.RenderConfig,
    max_frames: int,
    target_fps: float,
) -> Tuple[bool, List[config.ASCIIRenderResult], List[int]]:
    if raw_bytes is not None:
        if len(raw_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        if len(raw_bytes) > _MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
            )

        suffix = Path(filename).suffix.lower() if filename else ""
        if _looks_like_video(raw_bytes, suffix, upload_ct):
            ext = suffix if suffix in media.VIDEO_EXTENSIONS else ".mp4"
            try:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_path = Path(tmp_dir) / f"upload{ext}"
                    tmp_path.write_bytes(raw_bytes)
                    with _RENDER_LOCK:
                        results, durations = media.render_media_frames(
                            tmp_path,
                            config=cfg,
                            max_frames=max_frames,
                            target_fps=target_fps,
                        )
                return True, results, durations
            except (ValueError, RuntimeError, OSError, cv2.error) as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid or corrupt video: {exc}"
                ) from exc

        if _looks_like_gif(raw_bytes, suffix, upload_ct):
            try:
                with Image.open(io.BytesIO(raw_bytes)) as img:
                    img.load()
                    is_anim = bool(
                        getattr(img, "is_animated", False) and getattr(img, "n_frames", 1) > 1
                    )
                    if not is_anim:
                        rgb = pipeline.load_image_rgb(img)
            except Image.DecompressionBombError as exc:
                raise HTTPException(
                    status_code=413, detail=f"Image exceeds maximum pixel limit: {exc}"
                ) from exc
            except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError) as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid or corrupt GIF: {exc}"
                ) from exc

            if is_anim:
                try:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        tmp_path = Path(tmp_dir) / "upload.gif"
                        tmp_path.write_bytes(raw_bytes)
                        with _RENDER_LOCK:
                            results, durations = media.render_media_frames(
                                tmp_path,
                                config=cfg,
                                max_frames=max_frames,
                                target_fps=target_fps,
                            )
                    return True, results, durations
                except Image.DecompressionBombError as exc:
                    raise HTTPException(
                        status_code=413, detail=f"Image exceeds maximum pixel limit: {exc}"
                    ) from exc
                except (
                    UnidentifiedImageError,
                    OSError,
                    ValueError,
                    RuntimeError,
                    SyntaxError,
                    EOFError,
                    cv2.error,
                ) as exc:
                    raise HTTPException(
                        status_code=400, detail=f"Invalid or corrupt animated GIF: {exc}"
                    ) from exc

            res = _render_single_frame(rgb, cfg)
            return False, [res], [100]

        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                rgb = pipeline.load_image_rgb(img)
        except Image.DecompressionBombError as exc:
            raise HTTPException(
                status_code=413, detail=f"Image exceeds maximum pixel limit: {exc}"
            ) from exc
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError, EOFError) as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid or corrupt image: {exc}"
            ) from exc

        res = _render_single_frame(rgb, cfg)
        return False, [res], [100]

    if not sample_name:
        raise HTTPException(
            status_code=400, detail="Provide either a 'file' upload or a 'sample' name"
        )
    if sample_name not in pipeline.SAMPLE_IMAGE_NAMES:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown sample '{sample_name}'. Valid: {pipeline.SAMPLE_IMAGE_NAMES}",
        )

    rgb = pipeline.make_sample_image(sample_name, width=sample_width, height=sample_height)
    res = _render_single_frame(rgb, cfg)
    return False, [res], [100]


def _normalize_export_format(raw_fmt: Any) -> str:
    if raw_fmt is None or not str(raw_fmt).strip():
        raise HTTPException(status_code=422, detail="Missing required 'format' parameter")
    fmt_norm = str(raw_fmt).strip().lower().lstrip(".")
    fmt_norm = _FORMAT_ALIASES.get(fmt_norm, fmt_norm)
    if fmt_norm not in _ALL_EXPORT_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported export format: {raw_fmt!r}. Valid: {_ALL_EXPORT_FORMATS}",
        )
    return fmt_norm


def _export_payload(
    animated: bool,
    results: List[config.ASCIIRenderResult],
    durations: List[int],
    cfg: config.RenderConfig,
    fmt: str,
    font_size: int,
    bg_hex: str,
    fg_hex: str,
    title: str,
) -> Tuple[bytes, str, str]:
    if fmt in _ANIMATED_FORMATS:
        if not animated:
            raise HTTPException(
                status_code=400,
                detail=f"Animated export format '{fmt}' requires animated GIF or video input",
            )
        if fmt == "html-anim":
            doc = media.export_ascii_html_animation(
                results, durations, title=title, bg_hex=bg_hex, fg_hex=fg_hex
            )
            return doc.encode("utf-8"), "text/html; charset=utf-8", "html"

        with tempfile.TemporaryDirectory() as tmp_dir:
            if fmt == "gif":
                out_path = Path(tmp_dir) / "ascii_art.gif"
                try:
                    media.export_ascii_gif(
                        results,
                        durations,
                        out_path,
                        font_size=font_size,
                        bg_color=bg_hex,
                        fg_color=fg_hex,
                        font_path=cfg.font_path,
                    )
                except (ValueError, RuntimeError, OSError) as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc
                return out_path.read_bytes(), "image/gif", "gif"

            out_path = Path(tmp_dir) / f"ascii_art.{fmt}"
            try:
                media.export_ascii_video(
                    results,
                    durations,
                    out_path,
                    font_size=font_size,
                    bg_color=bg_hex,
                    fg_color=fg_hex,
                    font_path=cfg.font_path,
                )
            except (ValueError, RuntimeError, OSError, cv2.error) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            mime = "video/mp4" if fmt == "mp4" else "video/x-msvideo"
            return out_path.read_bytes(), mime, fmt

    try:
        raw_bytes, mime_type = exporters.export_static_bytes(
            results[0],
            fmt,
            title=title,
            bg_hex=bg_hex,
            fg_hex=fg_hex,
            font_size=font_size,
            font_path=cfg.font_path,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ext = "ans" if fmt == "ansi" else fmt
    return raw_bytes, mime_type, ext


def _resolve_color_hex(raw: Any, default_hex: str, field_name: str) -> str:
    if raw is None or not str(raw).strip():
        return default_hex
    text = str(raw).strip()
    if not _HEX_COLOR_RE.match(text):
        raise HTTPException(
            status_code=422, detail=f"{field_name} must be a #RRGGBB hex color, got {raw!r}"
        )
    return text


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ASCII_STUDIO // v2.0</title>
  <style>
    :root {
      --bg: #050605;
      --panel: #0a0d0a;
      --panel-alt: #0f140f;
      --panel-hover: #142014;
      --border: #1c2a1c;
      --border-strong: #2c432c;
      --fg: #cfeccf;
      --muted: #6f9a6f;
      --accent: #4ade80;
      --accent-amber: #fbbf24;
      --danger: #f87171;
      --stage-bg: #030403;
      --stage-fg: #e2fce2;
      --dot: rgba(120, 255, 160, 0.05);
      --glow-on: 1;
    }
    body.light-theme {
      --bg: #efeadf;
      --panel: #f8f5ed;
      --panel-alt: #ebe5d8;
      --panel-hover: #e0d8c6;
      --border: #cfc6b4;
      --border-strong: #8f8573;
      --fg: #1c1917;
      --muted: #645d54;
      --accent: #b45309;
      --accent-amber: #0f766e;
      --danger: #b91c1c;
      --stage-bg: #fdfbf6;
      --stage-fg: #1c1917;
      --dot: rgba(0, 0, 0, 0.06);
      --glow-on: 0;
    }
    * { box-sizing: border-box; }
    ::selection { background: var(--accent); color: var(--bg); }
    html { scrollbar-color: var(--border-strong) var(--bg); }
    body {
      /* derived on body: follows the phosphor switch (root) and light theme */
      --accent-soft: color-mix(in srgb, var(--accent) 14%, transparent);
      --accent-glow: color-mix(in srgb, var(--accent) 55%, transparent);
      --accent-hover: color-mix(in srgb, var(--accent) 80%, white);
      margin: 0;
      min-height: 100vh;
      background:
        radial-gradient(ellipse at 50% -10%, var(--accent-soft), transparent 60%),
        radial-gradient(var(--dot) 1px, transparent 1.2px) 0 0 / 14px 14px,
        var(--bg);
      color: var(--fg);
      font-family:
        "Cascadia Mono",
        "JetBrains Mono",
        "Consolas",
        "DejaVu Sans Mono",
        ui-monospace,
        monospace;
      font-size: 12.5px;
      display: flex;
      flex-direction: column;
    }

    /* header */
    header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      padding: 10px 18px;
      background: color-mix(in srgb, var(--panel) 90%, transparent);
      border-bottom: 1px solid var(--border-strong);
      box-shadow: 0 1px 0 var(--accent-soft), 0 10px 30px -20px var(--accent-glow);
      position: sticky;
      top: 0;
      z-index: 5;
      backdrop-filter: blur(6px);
    }
    .brand { display: flex; align-items: center; gap: 14px; font-weight: 700; }
    .brand-mark { display: none; }
    .logo {
      margin: 0;
      font-family: inherit;
      font-size: 12px;
      line-height: 1;
      color: var(--accent);
      text-shadow: 0 0 calc(8px * var(--glow-on)) var(--accent-glow);
      white-space: pre;
    }
    .brand-word {
      display: flex;
      flex-direction: column;
      gap: 4px;
      font-size: 11px;
      color: var(--muted);
      font-weight: 500;
    }
    .brand-word b { color: var(--fg); font-size: 13px; letter-spacing: 0.3em; }
    .cursor-blink {
      display: inline-block;
      width: 7px;
      height: 12px;
      background: var(--accent);
      box-shadow: 0 0 calc(8px * var(--glow-on)) var(--accent-glow);
      vertical-align: -2px;
      animation: blink 1.1s steps(2, start) infinite;
    }
    @keyframes blink { to { visibility: hidden; } }
    .version-pill, .badge {
      font-size: 11px;
      font-weight: 600;
      padding: 2px 8px;
      background: var(--stage-bg);
      border: 1px solid var(--border);
      color: var(--muted);
      font-variant-numeric: tabular-nums;
      white-space: nowrap;
    }
    .version-pill {
      color: var(--accent-amber);
      border-color: color-mix(in srgb, var(--accent-amber) 40%, transparent);
    }
    #status-badge {
      color: var(--accent);
      border-color: color-mix(in srgb, var(--accent) 35%, transparent);
    }
    #status-badge::before { content: "\\25CF  "; }
    .header-actions { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }

    /* controls */
    button, select, input[type="text"] {
      font: inherit;
      font-size: 11.5px;
      color: var(--fg);
      background: var(--panel-alt);
      border: 1px solid var(--border-strong);
      border-radius: 0;
      padding: 5px 9px;
    }
    select { cursor: pointer; }
    select:focus, input[type="text"]:focus, button:focus-visible {
      outline: 1px solid var(--accent);
      outline-offset: 1px;
      border-color: var(--accent);
    }
    input[type="text"]::placeholder { color: var(--muted); opacity: 0.7; }
    button {
      cursor: pointer;
      font-weight: 600;
      letter-spacing: 0.04em;
      text-transform: uppercase;
      transition: background-color 0.12s, color 0.12s, border-color 0.12s, box-shadow 0.12s;
    }
    button::before { content: "["; margin-right: 5px; color: var(--muted); }
    button::after { content: "]"; margin-left: 5px; color: var(--muted); }
    button:hover:not(:disabled) {
      background: var(--accent-soft);
      border-color: var(--accent);
      color: var(--accent);
      box-shadow: 0 0 calc(12px * var(--glow-on)) -2px var(--accent-glow);
    }
    button:hover:not(:disabled)::before, button:hover:not(:disabled)::after {
      color: var(--accent);
    }
    button:active:not(:disabled) { transform: translateY(1px); }
    button.primary {
      background: var(--accent);
      color: var(--bg);
      border-color: var(--accent);
      font-weight: 800;
      box-shadow: 0 0 calc(14px * var(--glow-on)) -3px var(--accent-glow);
    }
    button.primary::before, button.primary::after { color: inherit; opacity: 0.6; }
    button.primary:hover:not(:disabled) { background: var(--accent-hover); color: var(--bg); }
    button:disabled { opacity: 0.3; cursor: not-allowed; }

    /* layout */
    .workspace { flex: 1; display: grid; grid-template-columns: 330px 1fr; min-height: 0; }
    aside {
      background: color-mix(in srgb, var(--panel) 92%, transparent);
      border-right: 1px solid var(--border-strong);
      padding: 14px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .dropzone {
      border: 1px dashed var(--border-strong);
      padding: 18px 10px;
      text-align: center;
      cursor: pointer;
      font-size: 11.5px;
      letter-spacing: 0.06em;
      color: var(--muted);
      background:
        repeating-linear-gradient(45deg, transparent 0 8px, var(--accent-soft) 8px 9px),
        var(--stage-bg);
      transition: color 0.15s, border-color 0.15s, box-shadow 0.15s;
    }
    .dropzone::before {
      content: "\\2191";
      display: block;
      font-size: 22px;
      margin-bottom: 6px;
      color: var(--accent);
      text-shadow: 0 0 calc(10px * var(--glow-on)) var(--accent-glow);
    }
    .dropzone:hover, .dropzone.dragover, .dropzone:focus-visible {
      border-color: var(--accent);
      border-style: solid;
      color: var(--accent);
      outline: none;
      box-shadow:
        inset 0 0 24px var(--accent-soft),
        0 0 calc(16px * var(--glow-on)) -6px var(--accent-glow);
    }
    .sample-bar { display: grid; grid-template-columns: 1fr auto; gap: 6px; align-items: center; }
    .tabs {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      border: 1px solid var(--border-strong);
    }
    .tab-btn {
      background: transparent;
      border: 0;
      border-right: 1px solid var(--border-strong);
      color: var(--muted);
      padding: 7px 4px;
      font-size: 10.5px;
      letter-spacing: 0.08em;
    }
    .tab-btn:last-child { border-right: 0; }
    .tab-btn::before, .tab-btn::after { content: none; }
    .tab-btn:hover:not(:disabled) { box-shadow: none; }
    .tab-btn.active, .tab-btn.active:hover:not(:disabled) {
      background: var(--accent);
      color: var(--bg);
    }
    .tab-panel { display: flex; flex-direction: column; gap: 14px; }
    .tab-panel.hidden-panel { display: none; }

    /* sections drawn like box-drawing frames: title sits on the top border */
    .section {
      position: relative;
      border: 1px solid var(--border-strong);
      padding: 16px 11px 11px;
      margin-top: 6px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      background: var(--stage-bg);
    }
    .section::before, .section::after {
      content: "+";
      position: absolute;
      bottom: -7px;
      font-size: 11px;
      line-height: 1;
      color: var(--accent);
      background: var(--stage-bg);
    }
    .section::before { right: -4px; }
    .section::after { left: -4px; }
    .section h2 {
      position: absolute;
      top: -8px;
      left: 8px;
      margin: 0;
      padding: 0 6px;
      font-size: 10.5px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.14em;
      line-height: 15px;
      color: var(--accent-amber);
      background: var(--stage-bg);
    }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
    .field { display: flex; flex-direction: column; gap: 4px; font-size: 11px; min-width: 0; }
    .field label {
      color: var(--muted);
      letter-spacing: 0.06em;
      text-transform: uppercase;
      font-size: 10.5px;
    }
    .field select, .field input[type="text"] { width: 100%; }
    .field-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .field-row span {
      font-variant-numeric: tabular-nums;
      font-size: 11px;
      color: var(--accent);
      text-shadow: 0 0 calc(6px * var(--glow-on)) var(--accent-glow);
      text-align: right;
    }
    .field-row span::before { content: "= "; color: var(--muted); text-shadow: none; }

    /* sliders: dotted track + block cursor thumb */
    input[type="range"] {
      -webkit-appearance: none;
      appearance: none;
      width: 100%;
      height: 14px;
      margin: 2px 0;
      background: transparent;
      cursor: pointer;
    }
    input[type="range"]::-webkit-slider-runnable-track {
      height: 6px;
      background:
        radial-gradient(circle, var(--border-strong) 1.1px, transparent 1.5px)
        0 50% / 6px 6px repeat-x;
    }
    input[type="range"]::-moz-range-track {
      height: 6px;
      background:
        radial-gradient(circle, var(--border-strong) 1.1px, transparent 1.5px)
        0 50% / 6px 6px repeat-x;
    }
    input[type="range"]::-moz-range-progress { height: 2px; background: var(--accent); }
    input[type="range"]::-webkit-slider-thumb {
      -webkit-appearance: none;
      width: 9px;
      height: 14px;
      margin-top: -4px;
      background: var(--accent);
      border: 0;
      box-shadow: 0 0 calc(8px * var(--glow-on)) var(--accent-glow);
    }
    input[type="range"]::-moz-range-thumb {
      width: 9px;
      height: 14px;
      border: 0;
      border-radius: 0;
      background: var(--accent);
      box-shadow: 0 0 calc(8px * var(--glow-on)) var(--accent-glow);
    }
    input[type="range"]:focus-visible { outline: 1px dotted var(--accent); }

    /* checkboxes rendered as [ ] / [x] */
    .checks { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 11px; }
    .checks label {
      display: flex;
      align-items: center;
      gap: 6px;
      padding: 5px 7px;
      border: 1px solid var(--border);
      color: var(--muted);
      cursor: pointer;
      user-select: none;
      letter-spacing: 0.05em;
      transition: border-color 0.12s, color 0.12s;
    }
    .checks label:hover { border-color: var(--accent); color: var(--fg); }
    .checks label:has(input:checked) {
      color: var(--accent);
      border-color: color-mix(in srgb, var(--accent) 45%, transparent);
      background: var(--accent-soft);
    }
    .checks input[type="checkbox"] {
      appearance: none;
      -webkit-appearance: none;
      margin: 0;
      font: inherit;
      color: inherit;
      cursor: pointer;
    }
    .checks input[type="checkbox"]::before { content: "[ ]"; white-space: pre; }
    .checks input[type="checkbox"]:checked::before { content: "[x]"; }
    .checks input[type="checkbox"]:focus-visible { outline: 1px dotted var(--accent); }

    /* stage */
    main {
      display: flex;
      flex-direction: column;
      min-width: 0;
      min-height: 0;
      padding: 14px 16px;
      gap: 10px;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      background: color-mix(in srgb, var(--panel) 92%, transparent);
      border: 1px solid var(--border-strong);
      padding: 7px 10px;
    }
    .export-group { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
    .export-group::before {
      content: "EXPORT >";
      color: var(--muted);
      font-size: 10.5px;
      letter-spacing: 0.1em;
      margin-right: 4px;
    }
    .export-divider { width: 1px; height: 18px; background: var(--border-strong); margin: 0 4px; }
    .exp-btn { padding: 3px 6px; font-size: 10.5px; }
    .exp-btn::before, .exp-btn::after { content: none; }
    #metrics-label { color: var(--accent); }
    .anim-bar {
      display: none;
      align-items: center;
      gap: 10px;
      background: color-mix(in srgb, var(--panel) 92%, transparent);
      border: 1px solid var(--border-strong);
      padding: 7px 10px;
      font-size: 11.5px;
    }
    .anim-bar.active { display: flex; flex-wrap: wrap; }
    .anim-bar #frame-scrub { flex: 1; min-width: 120px; width: auto; }
    .anim-bar label { display: flex; align-items: center; gap: 6px; color: var(--muted); }
    .anim-bar label input[type="range"] { width: 110px; }
    .error-banner {
      display: none;
      padding: 8px 10px;
      border: 1px solid var(--danger);
      border-left-width: 4px;
      color: var(--danger);
      background: color-mix(in srgb, var(--danger) 10%, transparent);
      font-size: 12px;
    }
    .error-banner::before { content: "!! ERR  "; font-weight: 800; }
    .error-banner.visible { display: block; }
    .stage-grid {
      flex: 1;
      display: grid;
      grid-template-columns: 224px 1fr;
      gap: 12px;
      min-height: 0;
    }
    .stage-grid.no-source { grid-template-columns: 1fr; }
    .source-card {
      background: color-mix(in srgb, var(--panel) 92%, transparent);
      border: 1px solid var(--border-strong);
      padding: 8px;
      display: flex;
      flex-direction: column;
      gap: 6px;
      align-self: start;
    }
    .source-card.hidden { display: none; }
    .source-file-badge {
      font-size: 11px;
      padding: 5px 7px;
      background: var(--stage-bg);
      border: 1px solid var(--border);
      color: var(--fg);
      word-break: break-word;
      line-height: 1.35;
    }
    .source-file-badge.hidden { display: none; }
    .source-wrap {
      position: relative;
      display: inline-block;
      line-height: 0;
      border: 1px solid var(--border);
      background: var(--stage-bg);
    }
    .source-wrap.hidden { display: none; }
    .source-wrap img { max-width: 100%; max-height: 220px; display: block; }
    .source-wrap img.hidden { display: none; }
    .source-wrap canvas { position: absolute; left: 0; top: 0; pointer-events: none; }

    /* the monitor */
    .art-viewport {
      position: relative;
      background:
        radial-gradient(ellipse at center, color-mix(in srgb,
        var(--accent) 6%, var(--stage-bg)) 0%, var(--stage-bg) 75%);
      color: var(--stage-fg);
      border: 1px solid var(--border-strong);
      border-radius: 10px;
      padding: 30px 20px 20px;
      overflow: auto;
      min-height: 420px;
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow:
        inset 0 0 0 6px var(--panel),
        inset 0 0 0 7px var(--border),
        inset 0 0 60px rgba(0, 0, 0, calc(0.6 * var(--glow-on))),
        0 0 calc(40px * var(--glow-on)) -18px var(--accent-glow);
    }
    .art-viewport::before {
      content: "\\25CF SIGNAL // OUT";
      position: absolute;
      top: 13px;
      left: 18px;
      font-size: 10px;
      letter-spacing: 0.2em;
      color: var(--muted);
      pointer-events: none;
    }
    .art-viewport.crt::after {
      content: "";
      position: absolute;
      inset: 0;
      border-radius: inherit;
      pointer-events: none;
      background:
        repeating-linear-gradient(to bottom, rgba(0, 0, 0, 0.18) 0 1px, transparent 1px 3px),
        radial-gradient(ellipse at center, transparent 55%, rgba(0, 0, 0, 0.45) 100%);
      animation: flicker 4s infinite steps(1);
    }
    body.light-theme .art-viewport.crt::after {
      background:
        repeating-linear-gradient(to bottom, rgba(0, 0, 0,
        0.05) 0 1px, transparent 1px 3px);
    }
    @keyframes flicker {
      0%, 100% { opacity: 1; }
      47% { opacity: 0.9; }
      48% { opacity: 1; }
      81% { opacity: 0.95; }
    }
    .art-viewport pre {
      margin: 0;
      font-family: "Consolas", "Cascadia Mono", "DejaVu Sans Mono", monospace;
      font-size: 8px;
      line-height: 1.05;
      white-space: pre;
      text-shadow:
        0 0 calc(4px * var(--glow-on))
        color-mix(in srgb, var(--stage-fg) 35%, transparent);
    }
    @media (prefers-reduced-motion: reduce) {
      .cursor-blink, .art-viewport.crt::after { animation: none; }
    }
    @media (max-width: 960px) {
      .workspace { grid-template-columns: 1fr; }
      aside { border-right: none; border-bottom: 1px solid var(--border-strong); }
      .stage-grid { grid-template-columns: 1fr; }
      .logo { display: none; }
      header { position: static; }
    }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="brand-mark">&gt;_</span>
      <pre class="logo" aria-hidden="true">▄▀█ █▀ █▀▀ █ █
█▀█ ▄█ █▄▄ █ █</pre>
      <span class="brand-word"><b>ASCII_STUDIO</b>
        <span>&gt; structure-aware text art
          <span class="cursor-blink" aria-hidden="true"></span></span></span>
      <span class="version-pill">v2.0</span>
      <span id="status-badge" class="badge" role="status" aria-live="polite">Ready</span>
    </div>
    <div class="header-actions">
      <button id="phosphor-btn" type="button">PHOSPHOR: GRN</button>
      <button id="crt-btn" type="button">CRT: ON</button>
      <button id="theme-btn" type="button">Light Theme</button>
      <button id="copy-btn" type="button">Copy Text</button>
      <button id="cfg-export-btn" type="button">Save Config</button>
      <button id="cfg-import-btn" type="button">Load Config</button>
      <input id="cfg-import-file" type="file" accept=".json,application/json" hidden />
    </div>
  </header>

  <div class="workspace">
    <aside>
      <div id="dropzone" class="dropzone" tabindex="0">
        [ DROP_MEDIA ] image, GIF, or video (or click)
        <input id="file-input" type="file"
          accept="image/*,.gif,.mp4,.avi,.mov,.mkv,.webm" hidden />
      </div>

      <div class="sample-bar">
        <select id="sample-select" aria-label="Built-in Sample"></select>
        <button id="use-sample-btn" class="primary" type="button">LOAD</button>
      </div>

      <div class="tabs" role="tablist">
        <button class="tab-btn active" type="button" data-tab="studio">1:ENGINE</button>
        <button class="tab-btn" type="button" data-tab="tune">2:SIGNAL</button>
        <button class="tab-btn" type="button" data-tab="media">3:TAPE</button>
      </div>

      <div id="tab-studio" class="tab-panel">
        <div class="section">
          <h2>// PRESET &amp; ENGINE</h2>
          <div class="field">
            <label for="preset-select">Preset</label>
            <select id="preset-select"></select>
          </div>
          <div class="grid-2">
            <div class="field">
              <label for="mode-select">Mode</label>
              <select id="mode-select"></select>
            </div>
            <div class="field">
              <label for="style-select">Style</label>
              <select id="style-select"></select>
            </div>
          </div>
          <div class="grid-2">
            <div class="field">
              <label for="color-mode-select">Color</label>
              <select id="color-mode-select"></select>
            </div>
            <div class="field">
              <label for="palette-select">Palette</label>
              <select id="palette-select"></select>
            </div>
          </div>
          <div class="field">
            <label for="charset-select">Charset</label>
            <select id="charset-select"></select>
          </div>
          <div class="field">
            <label for="custom-chars-input">Custom Ramp</label>
            <input id="custom-chars-input" type="text" placeholder="e.g. .:-=+*#%@" />
          </div>
        </div>

        <div class="section">
          <h2>// GRID &amp; FLAGS</h2>
          <div class="field">
            <div class="field-row">
              <label for="width-range">Cols</label>
              <span id="width-val">120</span>
            </div>
            <input id="width-range" type="range" min="8" max="260" step="1" value="120" />
          </div>
          <div class="checks">
            <label><input id="dither-cb" type="checkbox" /> DITHER</label>
            <label><input id="invert-cb" type="checkbox" /> INVERT</label>
            <label><input id="face-crop-cb" type="checkbox" /> FACE_CROP</label>
            <label><input id="show-source-cb" type="checkbox" checked /> SRC_MON</label>
          </div>
        </div>
      </div>

      <div id="tab-tune" class="tab-panel hidden-panel">
        <div class="section">
          <h2>// SIGNAL TUNING</h2>
          <div class="field">
            <div class="field-row">
              <label for="clahe-range">CLAHE</label>
              <span id="clahe-val">3.0</span>
            </div>
            <input id="clahe-range" type="range" min="1.0" max="8.0" step="0.2" value="3.0" />
          </div>
          <div class="field">
            <div class="field-row">
              <label for="edge-range">EDGE_BOOST</label>
              <span id="edge-val">0.15</span>
            </div>
            <input id="edge-range" type="range" min="0.0" max="0.5" step="0.05" value="0.15" />
          </div>
          <div class="field">
            <div class="field-row">
              <label for="brightness-range">BRIGHTNESS</label>
              <span id="brightness-val">0.00</span>
            </div>
            <input id="brightness-range" type="range" min="-0.4" max="0.4" step="0.05" value="0" />
          </div>
          <div class="field">
            <div class="field-row">
              <label for="contrast-range">CONTRAST</label>
              <span id="contrast-val">1.00</span>
            </div>
            <input id="contrast-range" type="range" min="0.5" max="2.0" step="0.05" value="1.0" />
          </div>
          <div class="field">
            <div class="field-row">
              <label for="gamma-range">GAMMA</label>
              <span id="gamma-val">1.00</span>
            </div>
            <input id="gamma-range" type="range" min="0.4" max="2.5" step="0.05" value="1.0" />
          </div>
          <div class="checks">
            <label><input id="smooth-palette-cb" type="checkbox" checked /> SMOOTH_PAL</label>
            <label><input id="s-curve-cb" type="checkbox" checked /> S_CURVE</label>
          </div>
        </div>
      </div>

      <div id="tab-media" class="tab-panel hidden-panel">
        <div class="section">
          <h2>// MONITOR &amp; TAPE</h2>
          <div class="field">
            <div class="field-row">
              <label for="zoom-range">FONT_PX</label>
              <span id="zoom-val">8</span>
            </div>
            <input id="zoom-range" type="range" min="4" max="16" step="1" value="8" />
          </div>
          <div class="field">
            <div class="field-row">
              <label for="fps-range">TARGET_FPS</label>
              <span id="fps-val">12</span>
            </div>
            <input id="fps-range" type="range" min="4" max="30" step="1" value="12" />
          </div>
          <div class="field">
            <div class="field-row">
              <label for="max-frames-range">MAX_FRAMES</label>
              <span id="max-frames-val">60</span>
            </div>
            <input id="max-frames-range" type="range" min="10" max="240" step="5" value="60" />
          </div>
        </div>
      </div>
    </aside>

    <main>
      <div id="error-banner" class="error-banner" role="alert"></div>

      <div class="toolbar">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <button id="preset-prev-btn" type="button" title="Previous preset ([)">&lt;</button>
          <span id="metrics-label" class="badge">AWAITING_SIGNAL...</span>
          <button id="preset-next-btn" type="button" title="Next preset (])">&gt;</button>
          <button id="zoom-out-btn" type="button" title="Zoom out (-)">-</button>
          <button id="zoom-in-btn" type="button" title="Zoom in (+)">+</button>
        </div>
        <div class="export-group">
          <button class="exp-btn" data-fmt="txt" type="button">TXT</button>
          <button class="exp-btn" data-fmt="ansi" type="button">ANSI</button>
          <button class="exp-btn" data-fmt="html" type="button">HTML</button>
          <button class="exp-btn" data-fmt="svg" type="button">SVG</button>
          <button class="exp-btn" data-fmt="png" type="button">PNG</button>
          <button class="exp-btn" data-fmt="jpg" type="button">JPG</button>
          <button class="exp-btn" data-fmt="webp" type="button">WEBP</button>
          <span class="export-divider" aria-hidden="true"></span>
          <button class="exp-btn anim-only" data-fmt="gif" type="button" disabled>GIF</button>
          <button class="exp-btn anim-only" data-fmt="html-anim" type="button" disabled>
            H5_ANIM
          </button>
          <button class="exp-btn anim-only" data-fmt="mp4" type="button" disabled>MP4</button>
          <button class="exp-btn anim-only" data-fmt="avi" type="button" disabled>AVI</button>
        </div>
      </div>

      <div id="anim-bar" class="anim-bar">
        <button id="play-btn" type="button">Pause</button>
        <span id="frame-counter" class="badge">1 / 1</span>
        <input id="frame-scrub" type="range" min="0" max="0" step="1" value="0" />
        <label>
          SPEED:
          <input id="speed-range" type="range" min="0.25" max="2.5" step="0.25" value="1" />
          <span id="speed-val">1.00x</span>
        </label>
      </div>

      <div id="stage-grid" class="stage-grid">
        <div id="source-card" class="source-card">
          <span class="badge">SRC_MON // INPUT</span>
          <div id="source-file-badge" class="source-file-badge hidden"></div>
          <div id="source-wrap" class="source-wrap">
            <img id="source-img" alt="Source preview" />
            <canvas id="face-canvas"></canvas>
          </div>
        </div>
        <div id="art-viewport" class="art-viewport crt">
          <pre id="art"></pre>
        </div>
      </div>

      <div class="toolbar" style="padding:5px 10px;font-size:11px;color:var(--muted);">
        <span id="cell-hud">HOVER_STAGE: inspect cell | WHEEL: zoom | [ / ]: cycle preset</span>
        <span>KEYS: [D]ither [I]nvert [Space]Play/Pause</span>
      </div>
    </main>
  </div>

  <script>
    const state = {
      meta: null,
      uploadedFile: null,
      uploadedUrl: null,
      sampleName: "portrait_demo",
      lastResult: null,
      animated: false,
      frames: [],
      durations: [],
      frameIdx: 0,
      playing: true,
      animTimer: null,
      renderTimer: null,
      abortCtrl: null,
      extraConfig: {
        bilateral_d: 9,
        unsharp_strength: 1.5,
        directional_threshold: 0.32,
        aspect_ratio: null,
        auto_calibrate_font: true,
        font_path: null
      }
    };

    const el = (id) => document.getElementById(id);

    function setStatus(msg) {
      el("status-badge").textContent = msg;
    }

    function showError(msg) {
      const banner = el("error-banner");
      if (!msg) {
        banner.textContent = "";
        banner.classList.remove("visible");
        return;
      }
      banner.textContent = msg;
      banner.classList.add("visible");
    }

    function syncTheme(isLight) {
      document.body.classList.toggle("light-theme", isLight);
      el("theme-btn").textContent = isLight ? "Dark Theme" : "Light Theme";
    }

    function populateSelect(selectEl, items, selectedValue) {
      selectEl.innerHTML = "";
      for (const item of items) {
        const opt = document.createElement("option");
        opt.value = item;
        opt.textContent = item;
        if (item === selectedValue) opt.selected = true;
        selectEl.appendChild(opt);
      }
    }

    function updateSliderLabels() {
      el("width-val").textContent = el("width-range").value;
      el("clahe-val").textContent = parseFloat(el("clahe-range").value).toFixed(1);
      el("edge-val").textContent = parseFloat(el("edge-range").value).toFixed(2);
      el("brightness-val").textContent = parseFloat(el("brightness-range").value).toFixed(2);
      el("contrast-val").textContent = parseFloat(el("contrast-range").value).toFixed(2);
      el("gamma-val").textContent = parseFloat(el("gamma-range").value).toFixed(2);
      el("zoom-val").textContent = el("zoom-range").value;
      el("fps-val").textContent = el("fps-range").value;
      el("max-frames-val").textContent = el("max-frames-range").value;
      el("speed-val").textContent = parseFloat(el("speed-range").value).toFixed(2) + "x";
    }

    function applyZoom() {
      const px = el("zoom-range").value + "px";
      const pre = el("art-viewport").querySelector("pre");
      if (pre) pre.style.fontSize = px;
    }

    function getCurrentConfigDict() {
      return {
        width: parseInt(el("width-range").value, 10),
        character_set: el("charset-select").value,
        custom_chars: el("custom-chars-input").value,
        render_mode: el("mode-select").value,
        artistic_style: el("style-select").value,
        color_mode: el("color-mode-select").value,
        color_palette: el("palette-select").value,
        clahe_clip_limit: parseFloat(el("clahe-range").value),
        edge_enhancement: parseFloat(el("edge-range").value),
        brightness: parseFloat(el("brightness-range").value),
        contrast: parseFloat(el("contrast-range").value),
        gamma: parseFloat(el("gamma-range").value),
        smooth_palette: el("smooth-palette-cb").checked,
        use_s_curve: el("s-curve-cb").checked,
        dither: el("dither-cb").checked,
        crop_to_face: el("face-crop-cb").checked,
        invert: el("invert-cb").checked,
        bilateral_d: state.extraConfig.bilateral_d,
        unsharp_strength: state.extraConfig.unsharp_strength,
        directional_threshold: state.extraConfig.directional_threshold,
        aspect_ratio: state.extraConfig.aspect_ratio,
        auto_calibrate_font: state.extraConfig.auto_calibrate_font,
        font_path: state.extraConfig.font_path
      };
    }

    function applyConfigDict(cfg) {
      if (cfg.width !== undefined) el("width-range").value = cfg.width;
      if (cfg.render_mode) el("mode-select").value = cfg.render_mode;
      if (cfg.artistic_style) el("style-select").value = cfg.artistic_style;
      if (cfg.character_set) el("charset-select").value = cfg.character_set;
      el("custom-chars-input").value = cfg.custom_chars || "";
      if (cfg.color_mode) el("color-mode-select").value = cfg.color_mode;
      if (cfg.color_palette) el("palette-select").value = cfg.color_palette;
      if (cfg.clahe_clip_limit !== undefined) el("clahe-range").value = cfg.clahe_clip_limit;
      if (cfg.edge_enhancement !== undefined) el("edge-range").value = cfg.edge_enhancement;
      if (cfg.brightness !== undefined) el("brightness-range").value = cfg.brightness;
      if (cfg.contrast !== undefined) el("contrast-range").value = cfg.contrast;
      if (cfg.gamma !== undefined) el("gamma-range").value = cfg.gamma;
      if (cfg.smooth_palette !== undefined) el("smooth-palette-cb").checked = !!cfg.smooth_palette;
      if (cfg.use_s_curve !== undefined) el("s-curve-cb").checked = !!cfg.use_s_curve;
      if (cfg.dither !== undefined) el("dither-cb").checked = !!cfg.dither;
      if (cfg.crop_to_face !== undefined) el("face-crop-cb").checked = !!cfg.crop_to_face;
      if (cfg.invert !== undefined) {
        el("invert-cb").checked = !!cfg.invert;
        syncTheme(!!cfg.invert);
      }
      for (const k of Object.keys(state.extraConfig)) {
        if (k in cfg) state.extraConfig[k] = cfg[k];
      }
      updateSliderLabels();
    }

    function buildFormData(extra) {
      const fd = new FormData();
      if (state.uploadedFile) {
        fd.append("file", state.uploadedFile, state.uploadedFile.name);
      } else {
        fd.append("sample", state.sampleName);
      }
      const cfg = getCurrentConfigDict();
      for (const [k, v] of Object.entries(cfg)) {
        if (v !== null && v !== undefined) fd.append(k, String(v));
      }
      fd.append("max_frames", el("max-frames-range").value);
      fd.append("target_fps", el("fps-range").value);
      if (extra) {
        for (const [k, v] of Object.entries(extra)) fd.append(k, String(v));
      }
      return fd;
    }

    function updateSourcePreview(faceBox) {
      const show = el("show-source-cb").checked;
      el("source-card").classList.toggle("hidden", !show);
      el("stage-grid").classList.toggle("no-source", !show);
      if (!show) return;

      const img = el("source-img");
      const wrap = el("source-wrap");
      const fileBadge = el("source-file-badge");
      const canvas = el("face-canvas");

      if (state.uploadedFile && !state.uploadedUrl) {
        img.onload = null;
        img.removeAttribute("src");
        img.removeAttribute("data-src");
        img.classList.add("hidden");
        img.style.display = "none";
        wrap.classList.add("hidden");
        canvas.width = 0;
        canvas.height = 0;
        const ctx = canvas.getContext("2d");
        if (ctx) ctx.clearRect(0, 0, 0, 0);

        const fname = state.uploadedFile.name || "uploaded file";
        const ftype = (state.uploadedFile.type || "").toLowerCase();
        const isVideo = ftype.startsWith("video/") ||
          /\\.(mp4|avi|mov|mkv|webm)$/i.test(fname);
        fileBadge.textContent = (isVideo ? "Video: " : "File: ") + fname;
        fileBadge.classList.remove("hidden");
        return;
      }

      fileBadge.textContent = "";
      fileBadge.classList.add("hidden");
      wrap.classList.remove("hidden");
      img.classList.remove("hidden");
      img.style.display = "block";

      const targetSrc = state.uploadedUrl
        ? state.uploadedUrl
        : "/api/sample/" + encodeURIComponent(state.sampleName);
      if (img.getAttribute("data-src") !== targetSrc) {
        img.setAttribute("data-src", targetSrc);
        img.src = targetSrc;
      }
      const drawOverlay = () => {
        const w = img.clientWidth || 0;
        const h = img.clientHeight || 0;
        canvas.width = w;
        canvas.height = h;
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, w, h);
        if (faceBox && img.naturalWidth > 0 && img.naturalHeight > 0) {
          const sx = w / img.naturalWidth;
          const sy = h / img.naturalHeight;
          ctx.strokeStyle = "#22c55e";
          ctx.lineWidth = 2;
          ctx.strokeRect(faceBox[0] * sx, faceBox[1] * sy, faceBox[2] * sx, faceBox[3] * sy);
        }
      };
      if (img.complete) drawOverlay();
      img.onload = drawOverlay;
    }

    function stopAnimation() {
      if (state.animTimer) {
        clearTimeout(state.animTimer);
        state.animTimer = null;
      }
    }

    function renderFrame(index) {
      if (!state.frames.length) return;
      state.frameIdx = index % state.frames.length;
      const frame = state.frames[state.frameIdx];
      el("art-viewport").innerHTML = frame.html_fragment;
      applyZoom();
      el("frame-scrub").value = String(state.frameIdx);
      el("frame-counter").textContent = (state.frameIdx + 1) + " / " + state.frames.length;
    }

    function tickAnimation() {
      stopAnimation();
      if (!state.animated || !state.playing || !state.frames.length) return;
      renderFrame(state.frameIdx);
      const speed = Math.max(0.25, parseFloat(el("speed-range").value) || 1.0);
      const dur = state.durations[state.frameIdx] || 100;
      const delay = Math.max(16, dur / speed);
      state.frameIdx = (state.frameIdx + 1) % state.frames.length;
      state.animTimer = setTimeout(tickAnimation, delay);
    }

    async function performRender() {
      if (state.abortCtrl) state.abortCtrl.abort();
      state.abortCtrl = new AbortController();
      setStatus("Rendering...");
      showError("");

      try {
        const resp = await fetch("/api/render", {
          method: "POST",
          body: buildFormData(),
          signal: state.abortCtrl.signal
        });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || "Render failed (" + resp.status + ")");
        }
        state.lastResult = data;
        state.animated = !!data.animated;
        stopAnimation();

        for (const btn of document.querySelectorAll(".anim-only")) {
          btn.disabled = !state.animated;
        }
        el("anim-bar").classList.toggle("active", state.animated);

        if (state.animated && Array.isArray(data.frames) && data.frames.length > 0) {
          state.frames = data.frames;
          state.durations = data.durations_ms || data.frames.map(() => 100);
          state.frameIdx = 0;
          state.playing = true;
          el("play-btn").textContent = "Pause";
          el("frame-scrub").max = String(state.frames.length - 1);
          tickAnimation();
        } else {
          state.frames = [];
          state.durations = [];
          el("art-viewport").innerHTML = data.html_fragment;
          applyZoom();
        }

        el("metrics-label").textContent =
          data.width + "x" + data.height + " | " + data.mode + " | " +
          Number(data.elapsed_ms).toFixed(1) + " ms";
        updateSourcePreview(data.face_box);
        setStatus("Ready");
      } catch (err) {
        if (err.name === "AbortError") return;
        showError(err.message || "Render request failed");
        setStatus("Error");
      }
    }

    function scheduleRender() {
      if (state.renderTimer) clearTimeout(state.renderTimer);
      state.renderTimer = setTimeout(performRender, 140);
    }

    async function exportFormat(fmt) {
      setStatus("Exporting " + fmt.toUpperCase() + "...");
      showError("");
      try {
        const isLight = document.body.classList.contains("light-theme");
        const resp = await fetch("/api/export", {
          method: "POST",
          body: buildFormData({
            format: fmt,
            bg_hex: isLight ? "#f8fafc" : "#0b0d12",
            fg_hex: isLight ? "#0f172a" : "#e8ecf2",
            font_size: "12"
          })
        });
        if (!resp.ok) {
          let detail = "Export failed (" + resp.status + ")";
          try {
            const errJson = await resp.json();
            if (errJson.detail) detail = errJson.detail;
          } catch (_) {}
          throw new Error(detail);
        }
        const blob = await resp.blob();
        const ext = fmt === "ansi" ? "ans" : (fmt === "html-anim" ? "html" : fmt);
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "ascii_art." + ext;
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        setStatus("Exported " + fmt.toUpperCase());
      } catch (err) {
        showError(err.message || "Export failed");
        setStatus("Error");
      }
    }

    function loadSelectedFile(file) {
      if (!file) return;
      if (state.uploadedUrl) URL.revokeObjectURL(state.uploadedUrl);
      state.uploadedFile = file;
      state.uploadedUrl = (file.type && file.type.startsWith("image/"))
        ? URL.createObjectURL(file)
        : null;
      updateSourcePreview(null);
      scheduleRender();
    }

    async function initStudio() {
      const resp = await fetch("/api/metadata");
      const meta = await resp.json();
      state.meta = meta;

      populateSelect(el("sample-select"), meta.samples, meta.samples[0]);
      populateSelect(
        el("preset-select"),
        ["(custom)"].concat(Object.keys(meta.presets)),
        "(custom)"
      );
      populateSelect(el("mode-select"), meta.render_modes, meta.defaults.render_mode);
      populateSelect(el("style-select"), meta.artistic_styles, meta.defaults.artistic_style);
      populateSelect(
        el("charset-select"),
        Object.keys(meta.character_sets),
        meta.defaults.character_set
      );
      populateSelect(el("color-mode-select"), meta.color_modes, meta.defaults.color_mode);
      populateSelect(
        el("palette-select"),
        Object.keys(meta.color_palettes),
        meta.defaults.color_palette
      );
      applyConfigDict(meta.defaults);

      el("preset-select").addEventListener("change", () => {
        const name = el("preset-select").value;
        if (name !== "(custom)" && meta.presets[name]) {
          applyConfigDict({ ...meta.defaults, ...meta.presets[name], custom_chars: "" });
          scheduleRender();
        }
      });

      const liveIds = [
        "mode-select", "style-select", "charset-select", "custom-chars-input",
        "color-mode-select", "palette-select", "width-range", "clahe-range",
        "edge-range", "brightness-range", "contrast-range", "gamma-range",
        "smooth-palette-cb", "s-curve-cb", "dither-cb", "face-crop-cb",
        "fps-range", "max-frames-range"
      ];
      for (const id of liveIds) {
        el(id).addEventListener("input", () => {
          updateSliderLabels();
          scheduleRender();
        });
        el(id).addEventListener("change", () => {
          updateSliderLabels();
          scheduleRender();
        });
      }

      el("invert-cb").addEventListener("change", () => {
        syncTheme(el("invert-cb").checked);
        scheduleRender();
      });

      el("show-source-cb").addEventListener("change", () => {
        updateSourcePreview(state.lastResult ? state.lastResult.face_box : null);
      });

      el("zoom-range").addEventListener("input", () => {
        updateSliderLabels();
        applyZoom();
      });

      el("theme-btn").addEventListener("click", () => {
        const next = !document.body.classList.contains("light-theme");
        syncTheme(next);
      });

      el("copy-btn").addEventListener("click", async () => {
        const active = state.animated && state.frames.length
          ? state.frames[state.frameIdx].text
          : (state.lastResult ? state.lastResult.text : "");
        if (!active) return;
        try {
          await navigator.clipboard.writeText(active);
          setStatus("Copied text");
        } catch (_) {
          setStatus("Copy failed");
        }
      });

      el("use-sample-btn").addEventListener("click", () => {
        if (state.uploadedUrl) URL.revokeObjectURL(state.uploadedUrl);
        state.uploadedFile = null;
        state.uploadedUrl = null;
        state.sampleName = el("sample-select").value;
        performRender();
      });

      el("sample-select").addEventListener("change", () => {
        if (!state.uploadedFile) {
          state.sampleName = el("sample-select").value;
          performRender();
        }
      });

      const dz = el("dropzone");
      dz.addEventListener("click", () => el("file-input").click());
      dz.addEventListener("dragover", (ev) => {
        ev.preventDefault();
        dz.classList.add("dragover");
      });
      dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
      dz.addEventListener("drop", (ev) => {
        ev.preventDefault();
        dz.classList.remove("dragover");
        if (ev.dataTransfer.files && ev.dataTransfer.files[0]) {
          loadSelectedFile(ev.dataTransfer.files[0]);
        }
      });
      el("file-input").addEventListener("change", (ev) => {
        if (ev.target.files && ev.target.files[0]) {
          loadSelectedFile(ev.target.files[0]);
        }
        ev.target.value = "";
      });

      el("play-btn").addEventListener("click", () => {
        state.playing = !state.playing;
        el("play-btn").textContent = state.playing ? "Pause" : "Play";
        if (state.playing) tickAnimation();
        else stopAnimation();
      });

      el("frame-scrub").addEventListener("input", () => {
        state.playing = false;
        el("play-btn").textContent = "Play";
        stopAnimation();
        renderFrame(parseInt(el("frame-scrub").value, 10) || 0);
      });

      el("speed-range").addEventListener("input", updateSliderLabels);

      for (const btn of document.querySelectorAll(".exp-btn")) {
        btn.addEventListener("click", () => exportFormat(btn.dataset.fmt));
      }

      el("cfg-export-btn").addEventListener("click", () => {
        const blob = new Blob([JSON.stringify(getCurrentConfigDict(), null, 2)], {
          type: "application/json"
        });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "ascii_studio_config.json";
        document.body.appendChild(a);
        a.click();
        a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });

      el("cfg-import-btn").addEventListener("click", () => el("cfg-import-file").click());
      el("cfg-import-file").addEventListener("change", async (ev) => {
        const file = ev.target.files && ev.target.files[0];
        if (!file) {
          ev.target.value = "";
          return;
        }
        try {
          const parsed = JSON.parse(await file.text());
          applyConfigDict(parsed);
          scheduleRender();
          setStatus("Config loaded");
        } catch (err) {
          showError("Invalid JSON config: " + err.message);
        } finally {
          ev.target.value = "";
        }
      });

      el("crt-btn").addEventListener("click", () => {
        const vp = el("art-viewport");
        const on = vp.classList.toggle("crt");
        el("crt-btn").textContent = on ? "CRT: ON" : "CRT: OFF";
      });

      const phosphors = [
        { name: "GRN", accent: "#4ade80", fg: "#e2fce2" },
        { name: "AMB", accent: "#fbbf24", fg: "#fef3c7" },
        { name: "CYN", accent: "#38bdf8", fg: "#e0f2fe" },
        { name: "WHT", accent: "#e2e8f0", fg: "#f8fafc" },
      ];
      let phosphorIdx = 0;
      el("phosphor-btn").addEventListener("click", () => {
        phosphorIdx = (phosphorIdx + 1) % phosphors.length;
        const p = phosphors[phosphorIdx];
        document.documentElement.style.setProperty("--accent", p.accent);
        document.documentElement.style.setProperty("--stage-fg", p.fg);
        el("phosphor-btn").textContent = "PHOSPHOR: " + p.name;
      });

      function stepZoom(delta) {
        const zr = el("zoom-range");
        const next = Math.max(4, Math.min(16, parseInt(zr.value, 10) + delta));
        if (next !== parseInt(zr.value, 10)) {
          zr.value = String(next);
          updateSliderLabels();
          applyZoom();
        }
      }
      el("zoom-in-btn").addEventListener("click", () => stepZoom(1));
      el("zoom-out-btn").addEventListener("click", () => stepZoom(-1));
      el("art-viewport").addEventListener("wheel", (ev) => {
        if (ev.ctrlKey || ev.shiftKey) {
          ev.preventDefault();
          stepZoom(ev.deltaY < 0 ? 1 : -1);
        }
      }, { passive: false });

      function cyclePreset(delta) {
        const sel = el("preset-select");
        if (!sel || sel.options.length <= 1) return;
        let idx = sel.selectedIndex + delta;
        if (idx < 1) idx = sel.options.length - 1;
        if (idx >= sel.options.length) idx = 1;
        sel.selectedIndex = idx;
        sel.dispatchEvent(new Event("change"));
      }
      el("preset-prev-btn").addEventListener("click", () => cyclePreset(-1));
      el("preset-next-btn").addEventListener("click", () => cyclePreset(1));

      el("art-viewport").addEventListener("mousemove", (ev) => {
        const art = el("art");
        const txt = art ? art.textContent : "";
        if (!txt) return;
        const lines = txt.split("\\n");
        const rect = art.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const relY = (ev.clientY - rect.top) / rect.height;
        const row = Math.max(0, Math.min(lines.length - 1, Math.floor(relY * lines.length)));
        const cols = Math.max(1, (lines[row] || "").length);
        const col = Math.max(
          0,
          Math.min(cols - 1, Math.floor(((ev.clientX - rect.left) / rect.width) * cols))
        );
        const ch = (lines[row] && lines[row][col]) || " ";
        const code = ch.charCodeAt(0).toString(16).toUpperCase().padStart(4, "0");
        el("cell-hud").textContent = `CELL [COL:${col} ROW:${row}] CHAR:'${ch}' U+${code}`;
      });

      document.addEventListener("keydown", (ev) => {
        const tag = (ev.target && ev.target.tagName) || "";
        if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
        if (ev.key === "[") cyclePreset(-1);
        else if (ev.key === "]") cyclePreset(1);
        else if (ev.key === "=" || ev.key === "+") stepZoom(1);
        else if (ev.key === "-") stepZoom(-1);
        else if (ev.key === "d" || ev.key === "D") {
          el("dither-cb").checked = !el("dither-cb").checked;
          scheduleRender();
        } else if (ev.key === "i" || ev.key === "I") {
          el("invert-cb").checked = !el("invert-cb").checked;
          el("invert-cb").dispatchEvent(new Event("change"));
        } else if (ev.key === " " && state.animated) {
          ev.preventDefault();
          el("play-btn").click();
        }
      });

      document.querySelectorAll(".tab-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          const target = btn.getAttribute("data-tab");
          document.querySelectorAll(".tab-btn").forEach((b) => {
            b.classList.toggle("active", b === btn);
          });
          document.querySelectorAll(".tab-panel").forEach((panel) => {
            panel.classList.toggle("hidden-panel", panel.id !== "tab-" + target);
          });
        });
      });

      updateSliderLabels();
      performRender();
    }

    initStudio().catch((err) => showError("Startup failed: " + err.message));
  </script>
</body>
</html>
"""

# UI layers, each in its own module and inlined so the page stays one self-contained response:
# interactive (palette, compare, styles, history), motion (intro, reveal, chips, drop zone), live
# (webcam, living ASCII export), help (tooltips and option hints) and pro (post effects, backdrop,
# style library). Order matters.
_UI_LAYERS = (
    (UI_PLUS_CSS, UI_PLUS_JS),
    (UI_FX_CSS, UI_FX_JS),
    (UI_LIVE_CSS, UI_LIVE_JS),
    (UI_HELP_CSS, UI_HELP_JS),
    (UI_PRO_CSS, UI_PRO_JS),
)
_INDEX_HTML = _INDEX_HTML.replace(
    "</head>", "  <style>" + "".join(css for css, _ in _UI_LAYERS) + "  </style>\n</head>", 1
).replace(
    "</body>", "".join(f"  <script>{js}  </script>\n" for _, js in _UI_LAYERS) + "</body>", 1
)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application for ASCII Studio Web UI."""
    app = FastAPI(title="ASCII Studio Web UI", version="2.0.0")

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse(content=_INDEX_HTML, status_code=200)

    @app.get("/api/health")
    async def health() -> Dict[str, str]:
        return {"status": "ok", "service": "ascii-studio", "version": "2.0.0"}

    @app.get("/api/metadata")
    async def metadata() -> Dict[str, Any]:
        return {
            "render_modes": list(config.RENDER_MODES),
            "artistic_styles": list(config.ARTISTIC_STYLES),
            "color_modes": list(config.COLOR_MODES),
            "color_palettes": {
                name: [list(rgb) for rgb in stops]
                for name, stops in config.COLOR_PALETTES.items()
            },
            "character_sets": dict(config.CHARACTER_SETS),
            "presets": {k: dict(v) for k, v in config.PRESETS.items()},
            "samples": list(pipeline.SAMPLE_IMAGE_NAMES),
            "defaults": config.RenderConfig().to_dict(),
            "static_formats": list(_STATIC_FORMATS),
            "animated_formats": list(_ANIMATED_FORMATS),
            "export_formats": {
                "static": list(_STATIC_FORMATS),
                "animated": list(_ANIMATED_FORMATS),
            },
        }

    @app.get("/api/sample/{sample_name}")
    async def get_sample_preview(sample_name: str) -> Response:
        if sample_name not in pipeline.SAMPLE_IMAGE_NAMES:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown sample '{sample_name}'. Valid: {pipeline.SAMPLE_IMAGE_NAMES}",
            )

        def _make_png() -> bytes:
            rgb = pipeline.make_sample_image(sample_name, width=480, height=360)
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            return buf.getvalue()

        png_bytes = await run_in_threadpool(_make_png)
        return Response(content=png_bytes, media_type="image/png")

    @app.post("/api/render")
    async def api_render(request: Request) -> Dict[str, Any]:
        fields, raw_bytes, filename, upload_ct = await _extract_request_payload(request)
        sample_name = str(fields.get("sample") or "").strip()
        cfg = _parse_render_config(fields)
        sample_width = _parse_bounded_int(fields, "sample_width", 480, 16, 2048)
        sample_height = _parse_bounded_int(fields, "sample_height", 360, 16, 2048)
        max_frames = _parse_bounded_int(fields, "max_frames", 60, 1, 240)
        target_fps = _parse_bounded_float(fields, "target_fps", 15.0, 1.0, 60.0)

        animated, results, durations = await run_in_threadpool(
            _render_from_source,
            raw_bytes,
            filename,
            upload_ct,
            sample_name,
            sample_width,
            sample_height,
            cfg,
            max_frames,
            target_fps,
        )

        first = results[0]
        face_box = list(first.face_box) if first.face_box is not None else None
        if not animated:
            return {
                "animated": False,
                "text": first.text,
                "html_fragment": exporters.render_html_fragment(first),
                "width": first.width,
                "height": first.height,
                "mode": first.mode,
                "aspect_ratio": first.aspect_ratio,
                "elapsed_ms": round(float(first.elapsed_ms), 3),
                "face_box": face_box,
                "config": cfg.to_dict(),
            }

        frame_items = [
            {
                "text": res.text,
                "html_fragment": exporters.render_html_fragment(res),
                "width": res.width,
                "height": res.height,
                "elapsed_ms": round(float(res.elapsed_ms), 3),
            }
            for res in results
        ]
        total_ms = round(sum(float(res.elapsed_ms) for res in results), 3)
        return {
            "animated": True,
            "text": first.text,
            "html_fragment": frame_items[0]["html_fragment"],
            "width": first.width,
            "height": first.height,
            "mode": first.mode,
            "aspect_ratio": first.aspect_ratio,
            "elapsed_ms": total_ms,
            "face_box": face_box,
            "frames": frame_items,
            "durations_ms": [int(d) for d in durations],
            "config": cfg.to_dict(),
        }

    @app.post("/api/export")
    async def api_export(request: Request) -> Response:
        fields, raw_bytes, filename, upload_ct = await _extract_request_payload(request)
        fmt = _normalize_export_format(fields.get("format") or fields.get("fmt"))
        sample_name = str(fields.get("sample") or "").strip()
        cfg = _parse_render_config(fields)
        sample_width = _parse_bounded_int(fields, "sample_width", 480, 16, 2048)
        sample_height = _parse_bounded_int(fields, "sample_height", 360, 16, 2048)
        max_frames = _parse_bounded_int(fields, "max_frames", 60, 1, 240)
        target_fps = _parse_bounded_float(fields, "target_fps", 15.0, 1.0, 60.0)
        font_size = _parse_bounded_int(fields, "font_size", 12, 6, 32)
        title = str(fields.get("title") or "ASCII Studio Art")
        default_bg = "#f8fafc" if cfg.invert else "#0b0d12"
        default_fg = "#0f172a" if cfg.invert else "#e8ecf2"
        bg_hex = _resolve_color_hex(fields.get("bg_hex"), default_bg, "bg_hex")
        fg_hex = _resolve_color_hex(fields.get("fg_hex"), default_fg, "fg_hex")

        animated, results, durations = await run_in_threadpool(
            _render_from_source,
            raw_bytes,
            filename,
            upload_ct,
            sample_name,
            sample_width,
            sample_height,
            cfg,
            max_frames,
            target_fps,
        )

        out_bytes, mime_type, ext = await run_in_threadpool(
            _export_payload,
            animated,
            results,
            durations,
            cfg,
            fmt,
            font_size,
            bg_hex,
            fg_hex,
            title,
        )
        return Response(
            content=out_bytes,
            media_type=mime_type,
            headers={"Content-Disposition": f'attachment; filename="ascii_art.{ext}"'},
        )

    return app


def launch_web(
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> None:
    """Launch the FastAPI + Uvicorn Web UI server."""
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"port must be an integer between 1 and 65535, got {port!r}")

    app = create_app()
    if open_browser:
        browser_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
        if ":" in browser_host and not browser_host.startswith("["):
            browser_host = f"[{browser_host}]"
        url = f"http://{browser_host}:{port}/"
        timer = threading.Timer(0.6, webbrowser.open, args=(url,))
        timer.daemon = True
        timer.start()

    uvicorn.run(app, host=host, port=port, log_level="info")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for `ascii-studio-web` and `python -m ascii_studio.web`."""
    parser = argparse.ArgumentParser(
        prog="ascii-studio-web",
        description="Launch the ASCII Studio v2.0 FastAPI Web UI",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host address to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port number to listen on")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not automatically open a browser tab"
    )
    parser.add_argument("--version", action="version", version="%(prog)s 2.0.0")
    args = parser.parse_args(argv)

    if not (1 <= args.port <= 65535):
        parser.error(f"--port must be between 1 and 65535, got {args.port}")

    launch_web(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
