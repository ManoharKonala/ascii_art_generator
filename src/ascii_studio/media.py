"""Animated GIF and video-to-ASCII decoding, stabilized rendering, playback, and export."""

from __future__ import annotations

import html
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageSequence

from .config import ASCIIRenderResult, RenderConfig
from .exporters import export_ansi, render_html_fragment, render_to_pil_image
from .pipeline import detect_and_crop_face, load_image_rgb
from .renderers import render_image

PathLike = Union[str, Path]

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
GIF_EXTENSIONS = {".gif"}


def is_video_file(path: PathLike) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_gif_file(path: PathLike) -> bool:
    p = Path(path)
    if p.suffix.lower() not in GIF_EXTENSIONS:
        return False
    try:
        with Image.open(p) as img:
            return bool(getattr(img, "is_animated", False) and getattr(img, "n_frames", 1) > 1)
    except Exception:
        return False


def is_animated_media(path: PathLike) -> bool:
    return is_video_file(path) or is_gif_file(path)


def _normalize_durations(
    num_frames: int,
    durations_ms: Sequence[int],
    default_ms: int = 100,
    min_ms: int = 20,
) -> List[int]:
    """Normalize per-frame durations to length `num_frames` with lower bound `min_ms`."""
    if num_frames <= 0:
        return []
    vals = [max(min_ms, int(d)) for d in durations_ms]
    if not vals:
        return [max(min_ms, int(default_ms))] * num_frames
    if len(vals) < num_frames:
        vals.extend([vals[-1]] * (num_frames - len(vals)))
    return vals[:num_frames]


def load_gif_frames(
    path: PathLike, max_frames: Optional[int] = None
) -> Tuple[List[np.ndarray], List[int]]:
    """Extract composited RGB frames and per-frame durations (ms) from a GIF."""
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    frames: List[np.ndarray] = []
    durations: List[int] = []
    with Image.open(path) as img:
        base_duration = int(img.info.get("duration", 100) or 100)
        for frame in ImageSequence.Iterator(img):
            rgba = frame.convert("RGBA")
            if rgba.size != img.size:
                rgba = rgba.resize(img.size, Image.Resampling.NEAREST)
            # Pillow's ImageSequence.Iterator already resolves GIF disposal (0/1/2/3);
            # composite each yielded frame onto a fresh opaque black canvas.
            bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
            composited = Image.alpha_composite(bg, rgba)
            frames.append(np.asarray(composited.convert("RGB"), dtype=np.uint8))
            dur = int(frame.info.get("duration", base_duration) or base_duration)
            durations.append(max(20, dur))
            if max_frames is not None and len(frames) >= max_frames:
                break
    if not frames:
        raise ValueError(f"No frames decoded from GIF: {path}")
    return frames, durations


def load_video_frames(
    path: PathLike,
    max_frames: Optional[int] = None,
    target_fps: Optional[float] = 15.0,
) -> Tuple[List[np.ndarray], List[int]]:
    """Extract RGB frames and durations (ms) from a video file using OpenCV."""
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")

    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 1e-3 or src_fps > 240.0:
            src_fps = 24.0

        step = 1
        effective_fps = src_fps
        if target_fps is not None and target_fps > 0 and src_fps > target_fps:
            step = max(1, int(round(src_fps / target_fps)))
            effective_fps = src_fps / step

        frame_duration_ms = max(16, int(round(1000.0 / effective_fps)))
        frames: List[np.ndarray] = []
        durations: List[int] = []
        idx = 0

        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append(rgb)
                durations.append(frame_duration_ms)
                if max_frames is not None and len(frames) >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No frames decoded from video: {path}")
    return frames, durations


def load_media_frames(
    path: PathLike,
    max_frames: Optional[int] = None,
    target_fps: Optional[float] = 15.0,
) -> Tuple[List[np.ndarray], List[int]]:
    """Load RGB frames and durations (ms) from a GIF, video, or static image."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Media file not found: {p}")

    if is_video_file(p):
        return load_video_frames(p, max_frames=max_frames, target_fps=target_fps)
    if p.suffix.lower() in GIF_EXTENSIONS:
        return load_gif_frames(p, max_frames=max_frames)

    return [load_image_rgb(p)], [100]


def render_media_frames(
    source_path: PathLike,
    config: Optional[RenderConfig] = None,
    max_frames: Optional[int] = None,
    target_fps: Optional[float] = 15.0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[List[ASCIIRenderResult], List[int]]:
    """Render all frames of a GIF/video with stabilized face cropping."""
    cfg = config or RenderConfig()
    frames, durations = load_media_frames(
        source_path, max_frames=max_frames, target_fps=target_fps
    )

    crop_box: Optional[Tuple[int, int, int, int]] = None
    if cfg.crop_to_face and frames:
        _, crop_box = detect_and_crop_face(frames[0])

    # Disable per-frame Haar detection so framing stays locked across frames.
    frame_cfg = replace(cfg, crop_to_face=False)
    results: List[ASCIIRenderResult] = []
    total = len(frames)

    for i, rgb in enumerate(frames):
        if crop_box is not None:
            x, y, w, h = crop_box
            rgb = rgb[y : y + h, x : x + w]
        res = render_image(rgb, frame_cfg)
        if crop_box is not None:
            res.face_box = crop_box
        results.append(res)
        if progress_cb is not None:
            progress_cb(i + 1, total)

    return results, durations


def play_ascii_in_terminal(
    results: Sequence[ASCIIRenderResult],
    durations_ms: Sequence[int],
    loops: int = 1,
    use_ansi_color: bool = True,
) -> None:
    """Flicker-free terminal playback of pre-rendered ASCII frames."""
    if not results:
        return

    rendered_frames = [
        export_ansi(res) if use_ansi_color else res.text for res in results
    ]
    durs = _normalize_durations(len(rendered_frames), durations_ms, default_ms=100, min_ms=20)

    sys.stdout.write("\x1b[2J\x1b[?25l")
    sys.stdout.flush()
    try:
        iteration = 0
        while loops <= 0 or iteration < loops:
            for frame_str, dur_ms in zip(rendered_frames, durs):
                t0 = time.perf_counter()
                sys.stdout.write("\x1b[H" + frame_str + "\n")
                sys.stdout.flush()
                elapsed = time.perf_counter() - t0
                sleep_sec = max(0.0, dur_ms / 1000.0 - elapsed)
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
            iteration += 1
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[?25h\x1b[0m\n")
        sys.stdout.flush()


def export_ascii_gif(
    results: Sequence[ASCIIRenderResult],
    durations_ms: Sequence[int],
    output_path: PathLike,
    font_size: int = 10,
    bg_color: str = "#0b0d12",
    fg_color: str = "#ffffff",
    font_path: Optional[str] = None,
    loop: int = 0,
) -> Path:
    """Render ASCII frames into an animated GIF."""
    if not results:
        raise ValueError("Cannot export empty frame sequence to GIF")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pil_frames = [
        render_to_pil_image(
            res,
            font_size=font_size,
            bg_color=bg_color,
            fg_color=fg_color,
            font_path=font_path,
        )
        for res in results
    ]
    durs = _normalize_durations(len(pil_frames), durations_ms, default_ms=100, min_ms=20)
    duration_arg: Union[int, List[int]] = durs[0] if len(durs) == 1 else durs
    pil_frames[0].save(
        str(out),
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_arg,
        loop=loop,
        optimize=False,
    )
    return out


def export_ascii_video(
    results: Sequence[ASCIIRenderResult],
    durations_ms: Sequence[int],
    output_path: PathLike,
    font_size: int = 10,
    bg_color: str = "#0b0d12",
    fg_color: str = "#ffffff",
    font_path: Optional[str] = None,
) -> Path:
    """Render ASCII frames into an MP4/AVI video."""
    if not results:
        raise ValueError("Cannot export empty frame sequence to video")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    durs = _normalize_durations(len(results), durations_ms, default_ms=66, min_ms=16)
    avg_dur = max(16.0, float(np.mean(durs)))
    fps = float(np.clip(1000.0 / avg_dur, 1.0, 60.0))

    first_pil = render_to_pil_image(
        results[0],
        font_size=font_size,
        bg_color=bg_color,
        fg_color=fg_color,
        font_path=font_path,
    )
    # Ensure even dimensions for broad codec compatibility
    w = first_pil.width - (first_pil.width % 2)
    h = first_pil.height - (first_pil.height % 2)
    w = max(2, w)
    h = max(2, h)

    fourcc_str = "XVID" if out.suffix.lower() == ".avi" else "mp4v"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*fourcc_str), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to initialize VideoWriter for {out}")

    try:
        for idx, res in enumerate(results):
            pil_img = (
                first_pil
                if idx == 0
                else render_to_pil_image(
                    res,
                    font_size=font_size,
                    bg_color=bg_color,
                    fg_color=fg_color,
                    font_path=font_path,
                )
            )
            if pil_img.size != (w, h):
                pil_img = pil_img.resize((w, h), Image.Resampling.NEAREST)
            bgr = cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
            writer.write(bgr)
    finally:
        writer.release()

    return out


def export_ascii_html_animation(
    results: Sequence[ASCIIRenderResult],
    durations_ms: Sequence[int],
    output_path: Optional[PathLike] = None,
    title: str = "ASCII Studio Animation",
    bg_hex: str = "#0b0d12",
    fg_hex: str = "#e8ecf2",
) -> str:
    """Export a self-contained HTML5 animated ASCII player with play/pause and speed controls."""
    if not results:
        raise ValueError("Cannot export empty frame sequence to animated HTML")

    durs = _normalize_durations(len(results), durations_ms, default_ms=100, min_ms=20)
    frame_snippets = [render_html_fragment(res) for res in results]
    payload = json.dumps(
        [{"html": snippet, "ms": int(dur)} for snippet, dur in zip(frame_snippets, durs)]
    ).replace("</", "<\\/")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)}</title>
  <style>
    body {{
      margin: 0; padding: 24px; background: {html.escape(bg_hex)}; color: {html.escape(fg_hex)};
      font-family: "Consolas", "Cascadia Mono", "DejaVu Sans Mono", "Segoe UI Symbol", monospace;
      display: flex; flex-direction: column; align-items: center;
    }}
    .controls {{
      margin-bottom: 12px; display: flex; gap: 10px; align-items: center; font-size: 13px;
    }}
    button {{
      background: #1f2937; color: #f9fafb; border: 1px solid #374151;
      border-radius: 6px; padding: 5px 12px; cursor: pointer; font: inherit;
    }}
    #stage pre {{
      margin: 0; font-family: inherit; font-size: 9px; line-height: 1.05; white-space: pre;
    }}
  </style>
</head>
<body>
  <div class="controls">
    <button id="toggle">Pause</button>
    <span id="counter">1 / {len(results)}</span>
    <label>
      Speed: <input id="speed" type="range" min="0.25" max="2.5" step="0.25" value="1" />
    </label>
  </div>
  <div id="stage"></div>
  <script>
    const frames = {payload};
    const stage = document.getElementById("stage");
    const counter = document.getElementById("counter");
    const toggle = document.getElementById("toggle");
    const speedInput = document.getElementById("speed");
    let idx = 0, playing = true, timer = null;
    function renderNext() {{
      stage.innerHTML = frames[idx].html;
      counter.textContent = `${{idx + 1}} / ${{frames.length}}`;
      if (playing) {{
        const delay = Math.max(16, frames[idx].ms / parseFloat(speedInput.value));
        idx = (idx + 1) % frames.length;
        timer = setTimeout(renderNext, delay);
      }}
    }}
    toggle.onclick = () => {{
      playing = !playing;
      toggle.textContent = playing ? "Pause" : "Play";
      clearTimeout(timer);
      if (playing) renderNext();
    }};
    renderNext();
  </script>
</body>
</html>
"""
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(doc, encoding="utf-8")
    return doc
