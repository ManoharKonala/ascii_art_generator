"""Shared synthetic fixtures, markers, and subprocess/API helpers for E2E tests."""

from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
import tkinter as tk
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"

R2_REQUIRED_MODES = ("quadrant", "box_edge", "halftone")
R2_REQUIRED_STYLES = ("woodcut", "synthwave", "watercolor", "noir", "thermal")
BASELINE_STYLES = (
    "photorealistic",
    "sketch",
    "painting",
    "comic",
    "vintage",
    "cyberpunk",
    "minimalist",
    "abstract",
)


def pytest_configure(config: pytest.Config) -> None:
    """Register E2E tier markers dynamically without modifying pyproject.toml."""
    config.addinivalue_line("markers", "tier1: Isolated happy-path feature coverage tests")
    config.addinivalue_line("markers", "tier2: Boundary, corner-case, and negative input tests")
    config.addinivalue_line(
        "markers", "tier3: Cross-feature pairwise combinatorial and frontend parity tests"
    )
    config.addinivalue_line("markers", "tier4: Multi-step real-world end-to-end workflows")


def make_gradient_rgb(width: int = 96, height: int = 72) -> np.ndarray:
    """Create a deterministic smooth RGB gradient with diagonal contrast."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    r = np.tile(x, (height, 1))
    g = np.tile(y[:, None], (1, width))
    b = np.clip(((r.astype(np.int32) + g.astype(np.int32)) // 2), 0, 255).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def make_shapes_rgb(width: int = 96, height: int = 72) -> np.ndarray:
    """Create a synthetic high-contrast scene with rectangles, diagonals, and RGB regions."""
    img = Image.new("RGB", (width, height), (12, 16, 24))
    draw = ImageDraw.Draw(img)
    draw.rectangle([8, 8, width // 2 - 4, height - 9], fill=(220, 30, 30), outline=(255, 255, 255))
    draw.rectangle(
        [width // 2 + 4, 8, width - 9, height - 9], fill=(30, 60, 220), outline=(240, 240, 240)
    )
    draw.line([(4, 4), (width - 5, height - 5)], fill=(255, 255, 255), width=2)
    draw.ellipse([width // 3, height // 4, 2 * width // 3, 3 * height // 4], fill=(40, 210, 90))
    return np.asarray(img, dtype=np.uint8)


def make_portrait_like_rgb(width: int = 120, height: int = 120) -> np.ndarray:
    """Create a deterministic synthetic portrait-like composition (no external assets)."""
    img = Image.new("RGB", (width, height), (28, 34, 48))
    draw = ImageDraw.Draw(img)
    # Background gradient band
    for y in range(height):
        shade = int(20 + 60 * (y / max(1, height - 1)))
        draw.line([(0, y), (width, y)], fill=(shade, shade + 10, shade + 24))
    # Shoulders & head silhouette
    draw.ellipse(
        [width // 6, int(height * 0.72), 5 * width // 6, int(height * 1.2)],
        fill=(50, 80, 130),
    )
    draw.ellipse(
        [width // 4, height // 6, 3 * width // 4, int(height * 0.72)],
        fill=(225, 185, 155),
    )
    # Eyes & smile
    eye_y = int(height * 0.38)
    draw.ellipse([int(width * 0.36), eye_y, int(width * 0.43), eye_y + 7], fill=(25, 25, 30))
    draw.ellipse([int(width * 0.57), eye_y, int(width * 0.64), eye_y + 7], fill=(25, 25, 30))
    draw.arc(
        [int(width * 0.38), int(height * 0.45), int(width * 0.62), int(height * 0.60)],
        start=15,
        end=165,
        fill=(140, 50, 50),
        width=2,
    )
    return np.asarray(img, dtype=np.uint8)


def save_rgb_png(rgb: np.ndarray, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")
    return path


def make_exif_rotated_jpeg(path: Path, raw_width: int = 80, raw_height: int = 40) -> Path:
    """Write a JPEG with EXIF Orientation=6 (90 deg CW rotation -> transposed shape)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = make_gradient_rgb(width=raw_width, height=raw_height)
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[274] = 6  # Orientation tag = Rotate 90 CW
    img.save(path, format="JPEG", exif=exif)
    return path


def make_animated_gif(
    path: Path,
    n_frames: int = 4,
    size: Tuple[int, int] = (48, 36),
    duration_ms: int = 80,
    disposal: int = 0,
) -> Path:
    """Create a deterministic multi-frame animated GIF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    frames: List[Image.Image] = []
    for i in range(n_frames):
        frame = Image.new("RGBA", (w, h), (10, 12, 20, 255))
        draw = ImageDraw.Draw(frame)
        x0 = 4 + i * max(2, (w - 16) // max(1, n_frames))
        color = (240 - i * 40, 80 + i * 35, 60 + i * 40, 255)
        draw.rectangle([x0, 6, min(w - 2, x0 + 12), h - 6], fill=color)
        frames.append(frame)

    save_kwargs: Dict[str, object] = {
        "save_all": True,
        "append_images": frames[1:],
        "duration": duration_ms,
        "loop": 0,
    }
    if disposal:
        save_kwargs["disposal"] = disposal
    frames[0].save(path, format="GIF", **save_kwargs)
    return path


def make_synthetic_video(
    path: Path,
    n_frames: int = 8,
    fps: float = 24.0,
    size: Tuple[int, int] = (64, 48),
) -> Path:
    """Create a deterministic synthetic MP4 or AVI video with moving bright geometry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = size
    fourcc_code = "XVID" if path.suffix.lower() == ".avi" else "mp4v"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc_code), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open synthetic VideoWriter for {path}")
    try:
        for i in range(n_frames):
            frame = np.full((h, w, 3), 18, dtype=np.uint8)
            cx = int(10 + (w - 20) * (i / max(1, n_frames - 1)))
            cy = h // 2
            cv2.circle(frame, (cx, cy), min(w, h) // 5, (40, 210, 250), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def subprocess_env() -> Dict[str, str]:
    """Build subprocess environment with src/ and repo root on PYTHONPATH."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [str(SRC_DIR), str(REPO_ROOT)]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def run_art_generator_cli(
    args: Sequence[str],
    cwd: Optional[Path] = None,
    timeout: int = 25,
) -> subprocess.CompletedProcess[str]:
    """Invoke art_generator.py in a subprocess without assuming console scripts on PATH."""
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "art_generator.py"), *args],
        cwd=str(cwd or REPO_ROOT),
        env=subprocess_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def run_benchmark_cli(
    args: Sequence[str],
    cwd: Optional[Path] = None,
    timeout: int = 90,
) -> subprocess.CompletedProcess[str]:
    """Invoke benchmarks/run_benchmarks.py in a subprocess."""
    script = REPO_ROOT / "benchmarks" / "run_benchmarks.py"
    if not script.exists():
        raise FileNotFoundError(f"Missing required benchmark script: {script}")
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(cwd or REPO_ROOT),
        env=subprocess_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


_TK_MASTER: Optional[tk.Tk] = None


def _ensure_tk_master() -> tk.Tk:
    """Create or reuse a hidden session-level Tk master with transient .tcl retry."""
    global _TK_MASTER
    if _TK_MASTER is not None:
        try:
            if _TK_MASTER.winfo_exists():
                return _TK_MASTER
        except tk.TclError:
            _TK_MASTER = None

    last_exc: Optional[tk.TclError] = None
    for attempt in range(5):
        try:
            master = tk.Tk()
            master.withdraw()
            _TK_MASTER = master
            return master
        except tk.TclError as exc:
            msg = str(exc).lower()
            if any(
                tok in msg
                for tok in (
                    "init.tcl",
                    "tk.tcl",
                    "auto.tcl",
                    ".tcl",
                    "tcl_findlibrary",
                    "couldn't read file",
                )
            ):
                last_exc = exc
                gc.collect()
                time.sleep(0.05 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def pytest_unconfigure(config: pytest.Config) -> None:
    """Cleanly destroy any shared hidden Tk master at session end."""
    global _TK_MASTER
    if _TK_MASTER is not None:
        try:
            if _TK_MASTER.winfo_exists():
                _TK_MASTER.destroy()
        except tk.TclError:
            pass
        _TK_MASTER = None


@contextmanager
def tk_root() -> Iterator[tk.Toplevel]:
    """Create a withdrawn per-test Toplevel on a shared Tk master with deterministic cleanup."""
    gc.collect()
    master = _ensure_tk_master()
    win = tk.Toplevel(master)
    win.withdraw()
    try:
        yield win
    finally:
        try:
            if win.winfo_exists():
                win.destroy()
        except tk.TclError:
            pass
        try:
            if master.winfo_exists():
                master.update_idletasks()
        except tk.TclError:
            pass
        gc.collect()


def pump_tk_until(root: tk.Misc, predicate, timeout_sec: float = 8.0) -> bool:
    """Pump the Tk event loop until predicate() is True or timeout expires."""
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        root.update_idletasks()
        root.update()
        if predicate():
            return True
        time.sleep(0.02)
    return bool(predicate())


@pytest.fixture()
def e2e_gradient_rgb() -> np.ndarray:
    return make_gradient_rgb()


@pytest.fixture()
def e2e_shapes_rgb() -> np.ndarray:
    return make_shapes_rgb()


@pytest.fixture()
def e2e_sample_png(tmp_path: Path) -> Path:
    return save_rgb_png(make_shapes_rgb(), tmp_path / "sample.png")


@pytest.fixture()
def e2e_animated_gif(tmp_path: Path) -> Path:
    return make_animated_gif(tmp_path / "anim.gif")


@pytest.fixture()
def e2e_sample_mp4(tmp_path: Path) -> Path:
    return make_synthetic_video(tmp_path / "sample.mp4")


@pytest.fixture()
def e2e_web_client():
    """Return FastAPI TestClient for ascii_studio.web (deferred import for collection safety)."""
    from fastapi.testclient import TestClient

    from ascii_studio.web import create_app

    app = create_app()
    with TestClient(app) as client:
        yield client
