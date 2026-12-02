"""Font-measured character density calibration, aspect ratio detection, and LUT builders."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Clean, deduplicated fallback density map used when a font lacks a Unicode glyph.
FALLBACK_CHAR_DENSITIES: Dict[str, float] = {
    " ": 0.00,
    ".": 0.05,
    "`": 0.08,
    "^": 0.10,
    '"': 0.12,
    ",": 0.14,
    ":": 0.18,
    ";": 0.20,
    "I": 0.22,
    "l": 0.24,
    "!": 0.26,
    "i": 0.28,
    ">": 0.30,
    "<": 0.32,
    "~": 0.34,
    "+": 0.36,
    "_": 0.38,
    "-": 0.40,
    "?": 0.42,
    "]": 0.44,
    "[": 0.46,
    "}": 0.48,
    "{": 0.50,
    "1": 0.52,
    ")": 0.54,
    "(": 0.56,
    "|": 0.58,
    "\\": 0.60,
    "/": 0.62,
    "t": 0.64,
    "f": 0.66,
    "j": 0.68,
    "r": 0.70,
    "x": 0.72,
    "n": 0.74,
    "u": 0.76,
    "v": 0.78,
    "c": 0.80,
    "z": 0.82,
    "X": 0.84,
    "Y": 0.86,
    "U": 0.88,
    "J": 0.90,
    "C": 0.92,
    "L": 0.94,
    "Q": 0.96,
    "0": 0.98,
    "O": 1.00,
    "m": 1.02,
    "w": 1.04,
    "q": 1.06,
    "p": 1.08,
    "d": 1.10,
    "b": 1.12,
    "k": 1.14,
    "h": 1.16,
    "a": 1.18,
    "o": 1.20,
    "*": 1.22,
    "#": 1.24,
    "M": 1.26,
    "W": 1.28,
    "&": 1.30,
    "8": 1.32,
    "%": 1.34,
    "B": 1.36,
    "@": 1.38,
    "$": 1.40,
    # Unicode block & geometric symbols (single canonical density per glyph)
    "▁": 0.125,
    "▂": 0.250,
    "▃": 0.375,
    "▄": 0.500,
    "▅": 0.625,
    "▆": 0.750,
    "▇": 0.875,
    "█": 1.500,
    "▏": 0.188,
    "▎": 0.375,
    "▍": 0.563,
    "▌": 0.750,
    "▋": 0.938,
    "▊": 1.125,
    "▉": 1.313,
    "▐": 0.750,
    "▀": 0.750,
    "░": 0.350,
    "▒": 0.750,
    "▓": 1.150,
    "▫": 0.200,
    "□": 0.350,
    "○": 0.350,
    "◐": 0.750,
    "◑": 0.750,
    "◒": 0.750,
    "◓": 0.750,
    "▪": 0.950,
    "●": 1.200,
    "■": 1.300,
}

_FONT_CANDIDATES: Tuple[str, ...] = (
    "consola.ttf",
    "Consolas.ttf",
    "DejaVuSansMono.ttf",
    "LiberationMono-Regular.ttf",
    "CascadiaMono.ttf",
    "cour.ttf",
    "Courier New.ttf",
    "Menlo.ttc",
)

_BRAILLE_FONT_CANDIDATES: Tuple[str, ...] = (
    "CascadiaMono.ttf",
    "DejaVuSansMono.ttf",
    "seguisym.ttf",
    "NotoSansSymbols2-Regular.ttf",
    "FreeMono.ttf",
)


def _fallback_density(char: str) -> float:
    """Return calibrated fallback density on the unified [0..1.5] scale."""
    if char in FALLBACK_CHAR_DENSITIES:
        return FALLBACK_CHAR_DENSITIES[char]
    code = ord(char)
    if 0x2800 <= code <= 0x28FF:
        return ((code - 0x2800).bit_count() / 8.0) * 1.5
    return 0.5


def _render_glyph_bitmap(
    char: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    pad: int = 8,
    min_canvas: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render `char` onto an unclipped padded canvas; returns (full_arr, cropped_bbox_arr)."""
    bbox = font.getbbox(char)
    if bbox is None or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        empty = np.zeros((min_canvas, min_canvas), dtype=np.float32)
        return empty, np.zeros((0, 0), dtype=np.float32)

    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    cw = max(min_canvas, bw + 2 * pad)
    ch = max(min_canvas, bh + 2 * pad)
    img = Image.new("L", (cw, ch), 0)
    draw = ImageDraw.Draw(img)
    draw.text((pad - bbox[0], pad - bbox[1]), char, fill=255, font=font)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    cropped = arr[pad : pad + bh, pad : pad + bw].copy()
    return arr, cropped


@lru_cache(maxsize=16)
def _get_notdef_signature(
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> Optional[np.ndarray]:
    """Return cached cropped bitmap of the font's `.notdef` tofu glyph, or None if blank."""
    _, cropped = _render_glyph_bitmap("\uffff", font)
    if cropped.size == 0 or float(cropped.sum()) <= 1e-4:
        return None
    cropped.setflags(write=False)
    return cropped


def font_supports_glyph(
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont, char: str
) -> bool:
    """Return True if `font` renders a real non-`.notdef` glyph for `char`."""
    if char in (" ", "\u2800"):
        return True
    full_arr, cropped = _render_glyph_bitmap(char, font)
    if float(full_arr.sum()) <= 1e-4:
        return False
    notdef = _get_notdef_signature(font)
    if notdef is not None and cropped.shape == notdef.shape and np.array_equal(cropped, notdef):
        return False
    return True


@lru_cache(maxsize=16)
def resolve_monospace_font(
    font_path: Optional[str] = None, size: int = 24
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load the requested monospace font or best available system fallback."""
    candidates = (font_path,) + _FONT_CANDIDATES if font_path else _FONT_CANDIDATES
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


@lru_cache(maxsize=16)
def resolve_braille_font(
    font_path: Optional[str] = None, size: int = 24
) -> Optional[ImageFont.ImageFont | ImageFont.FreeTypeFont]:
    """Find a font with real, distinct Unicode Braille glyphs, or return None."""
    candidates = (font_path,) + _BRAILLE_FONT_CANDIDATES if font_path else _BRAILLE_FONT_CANDIDATES
    for candidate in candidates:
        if not candidate:
            continue
        try:
            font = ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
        if font_supports_glyph(font, "\u2801") and font_supports_glyph(font, "\u28ff"):
            _, b1 = _render_glyph_bitmap("\u2801", font)
            _, b2 = _render_glyph_bitmap("\u28ff", font)
            if b1.shape != b2.shape or not np.array_equal(b1, b2):
                return font
    return None


@lru_cache(maxsize=8)
def measure_font_metrics(
    font_path: Optional[str] = None, size: int = 24
) -> Tuple[float, float, float]:
    """Measure (cell_width, cell_height, aspect_ratio = width / height) for a monospace font."""
    font = resolve_monospace_font(font_path, size=size)
    # Prefer typographic advance width (includes sidebearings) over tight ink bbox
    widths: List[float] = []
    for sample in ("M", "#", "@", "W", "0"):
        if hasattr(font, "getlength"):
            adv = float(font.getlength(sample))
        else:
            bbox = font.getbbox(sample)
            adv = float(max(1, bbox[2] - bbox[0])) if bbox else 8.0
        widths.append(max(1.0, adv))
    cell_w = float(np.median(widths))

    # Measure vertical span across ascender + descender
    full_bbox = font.getbbox("█Mgpqy|_")
    cell_h = float(max(1, full_bbox[3] - full_bbox[1]))

    # Standard monospace line height adds slight leading (~1.15x)
    line_h = cell_h * 1.15
    aspect = float(np.clip(cell_w / line_h, 0.35, 0.85))
    return cell_w, line_h, aspect


def _measure_reference_ink(font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> float:
    """Measure unclipped ink of full block `'█'` as the 1.5 density reference."""
    full_arr, cropped = _render_glyph_bitmap("█", font)
    ink = float(full_arr.sum())
    notdef = _get_notdef_signature(font)
    is_notdef = (
        notdef is not None and cropped.shape == notdef.shape and np.array_equal(cropped, notdef)
    )
    if ink > 1e-4 and not is_notdef:
        return ink
    adv = float(font.getlength("M")) if hasattr(font, "getlength") else 14.0
    bbox = font.getbbox("M")
    h = float(max(1, (bbox[3] - bbox[1]) if bbox else 16))
    return max(1.0, adv * h * 0.85)


def _measure_single_glyph_coverage(
    char: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    canvas_size: int = 64,
    ref_ink: Optional[float] = None,
) -> float:
    """Render a character onto an unclipped canvas and compute density on the [0..1.5] scale."""
    if char == " ":
        return 0.0
    full_arr, cropped = _render_glyph_bitmap(char, font, min_canvas=canvas_size)
    ink = float(full_arr.sum())
    if ink <= 1e-4:
        return _fallback_density(char)
    notdef = _get_notdef_signature(font)
    if notdef is not None and cropped.shape == notdef.shape and np.array_equal(cropped, notdef):
        return _fallback_density(char)
    ref = ref_ink if ref_ink is not None else _measure_reference_ink(font)
    return (ink / max(1.0, ref)) * 1.5


@lru_cache(maxsize=64)
def calibrate_characters(
    charset: str,
    font_path: Optional[str] = None,
    auto_calibrate: bool = True,
) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Return unique characters sorted ascending by density and normalized densities [0..1]."""
    if not charset:
        charset = " .:-=+*#%@"

    # Deduplicate while preserving order
    unique_chars: List[str] = list(dict.fromkeys(charset))
    if len(unique_chars) == 1:
        single = np.array([0.0], dtype=np.float32)
        single.setflags(write=False)
        return (unique_chars[0],), single

    font = resolve_monospace_font(font_path, size=28) if auto_calibrate else None
    ref_ink = _measure_reference_ink(font) if font is not None else None

    pairs: List[Tuple[str, float]] = []
    for ch in unique_chars:
        if auto_calibrate and font is not None:
            density = _measure_single_glyph_coverage(ch, font, ref_ink=ref_ink)
        else:
            density = _fallback_density(ch)
        pairs.append((ch, float(density)))

    pairs.sort(key=lambda item: item[1])
    sorted_chars = tuple(ch for ch, _ in pairs)
    raw_densities = np.array([d for _, d in pairs], dtype=np.float32)

    d_min = float(raw_densities.min())
    d_max = float(raw_densities.max())
    if d_max - d_min > 1e-6:
        norm_densities = (raw_densities - d_min) / (d_max - d_min)
    else:
        norm_densities = np.linspace(0.0, 1.0, len(sorted_chars), dtype=np.float32)

    norm_densities.setflags(write=False)
    return sorted_chars, norm_densities


def build_char_lut(
    sorted_chars: Tuple[str, ...],
    norm_densities: np.ndarray,
    use_s_curve: bool = True,
    use_measured_thresholds: bool = True,
) -> np.ndarray:
    """Build a 256-entry lookup table mapping uint8 intensity [0..255] -> character index."""
    levels = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    if use_s_curve:
        levels = np.where(
            levels < 0.5,
            2.0 * levels * levels,
            1.0 - 2.0 * (1.0 - levels) * (1.0 - levels),
        )

    n = len(sorted_chars)
    if n <= 1:
        return np.zeros(256, dtype=np.int32)

    if use_measured_thresholds and len(norm_densities) == n:
        # Match each intensity level to the closest calibrated glyph density
        diffs = np.abs(levels[:, None] - norm_densities[None, :])
        indices = np.argmin(diffs, axis=1).astype(np.int32)
    else:
        indices = np.clip((levels * (n - 1)).astype(np.int32), 0, n - 1)
    return indices
