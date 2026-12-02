"""Vectorized ASCII, directional, half-block, Braille, quadrant, box-edge, halftone,
mosaic, brick, pixel, 1-bit dither, glyph-ramp and mixed renderers."""

from __future__ import annotations

import time
from typing import Optional, Tuple

import cv2
import numpy as np

from .calibration import build_char_lut, calibrate_characters
from .config import COLOR_PALETTES, ASCIIRenderResult, RenderConfig
from .pipeline import (
    ImageInput,
    compute_edge_boost,
    compute_sobel_gradients,
    floyd_steinberg_dither,
    map_palette_colors,
    ordered_bayer_dither,
    preprocess_image,
    resize_for_grid,
)

# Standard Unicode Braille dot bit masks for a 2-column × 4-row cell.
_BRAILLE_WEIGHTS = np.array(
    [
        [0x01, 0x08],
        [0x02, 0x10],
        [0x04, 0x20],
        [0x40, 0x80],
    ],
    dtype=np.int32,
)

# 2x2 subpixel quadrant glyphs indexed by TL=1, TR=2, BL=4, BR=8.
_QUADRANT_GLYPHS = np.array(list(" ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█"), dtype="<U1")
_QUADRANT_WEIGHTS = np.array([1, 2, 4, 8], dtype=np.int32)

# 4-neighbor box-drawing glyphs indexed by N=1, E=2, S=4, W=8.
_BOX_GLYPHS = np.array(list("·╵╶└╷│┌├╴┘─┴┐┤┬┼"), dtype="<U1")

# Ordered sparse-to-dense halftone dot ramp.
_HALFTONE_GLYPHS = np.array([" ", ".", "·", "•", "●"], dtype="<U1")

# Sparse-to-dense glyph ramps for the shape-based modes (size grows with brightness).
_RAMP_GLYPHS = {
    "cross": np.array([" ", "·", "+", "×", "╳"], dtype="<U1"),
    "diamond": np.array([" ", "·", "◇", "◈", "◆"], dtype="<U1"),
    "lines": np.array([" ", "┊", "╎", "│", "┃", "▌", "█"], dtype="<U1"),
    "diagonal": np.array([" ", "·", "/", "╱", "◢", "█"], dtype="<U1"),
}

# (top, bottom) pixel bits -> half-block glyph.
_HALF_GLYPHS = np.array([" ", "▄", "▀", "█"], dtype="<U1")


def _apply_luminance_transfer(rgb: np.ndarray, target_lum: np.ndarray) -> np.ndarray:
    """Adjust `rgb` to match `target_lum` [0..255] while preserving hue and avoiding clipping."""
    src = rgb.astype(np.float32)
    src_lum = 0.2126 * src[:, :, 0] + 0.7152 * src[:, :, 1] + 0.0722 * src[:, :, 2]
    dst_lum = target_lum.astype(np.float32)

    safe_src_lum = np.maximum(src_lum, 1e-4)
    max_ch = np.maximum(np.max(src, axis=2), 1e-4)
    max_safe = 255.0 / max_ch
    scale = dst_lum / safe_src_lum

    scaled = src * scale[:, :, None]
    mid = src * max_safe[:, :, None]
    mid_lum = src_lum * max_safe
    t = np.clip((dst_lum - mid_lum) / np.maximum(255.0 - mid_lum, 1e-4), 0.0, 1.0)
    compressed = mid + t[:, :, None] * (255.0 - mid)

    colored = np.where((scale <= max_safe)[:, :, None], scaled, compressed)
    neutral = np.repeat(dst_lum[:, :, None], 3, axis=2)
    out = np.where((src_lum > 1e-4)[:, :, None], colored, neutral)
    return np.clip(out, 0, 255).astype(np.uint8)


def _resolve_fg_colors(
    styled_rgb: np.ndarray,
    toned_gray: np.ndarray,
    char_norm_densities: Optional[np.ndarray],
    char_indices: Optional[np.ndarray],
    grid_w: int,
    aspect: float,
    config: RenderConfig,
) -> Optional[np.ndarray]:
    if config.color_mode == "none":
        return None

    if config.color_mode == "true_color":
        return resize_for_grid(styled_rgb, grid_w, aspect)

    if config.color_mode == "palette":
        cell_lum = resize_for_grid(toned_gray, grid_w, aspect)
        if config.dither:
            stops_n = max(2, len(COLOR_PALETTES.get(config.color_palette, (0, 1))))
            levels = stops_n if not config.smooth_palette else max(8, stops_n * 2)
            dithered = floyd_steinberg_dither(cell_lum.astype(np.float32) / 255.0, levels)
            cell_lum = np.clip(dithered * 255.0, 0, 255).astype(np.uint8)
        return map_palette_colors(cell_lum, config.color_palette, smooth=config.smooth_palette)

    if config.color_mode == "palette_density":
        if char_norm_densities is not None and char_indices is not None:
            density_img = (char_norm_densities[char_indices] * 255.0).astype(np.uint8)
            return map_palette_colors(
                density_img, config.color_palette, smooth=config.smooth_palette
            )
        cell_gray = resize_for_grid(toned_gray, grid_w, aspect)
        return map_palette_colors(cell_gray, config.color_palette, smooth=config.smooth_palette)

    return None


def _render_char_grid(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
    directional: bool,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    charset = config.resolve_charset()
    sorted_chars, norm_densities = calibrate_characters(
        charset,
        font_path=config.font_path,
        auto_calibrate=config.auto_calibrate_font,
    )
    lut = build_char_lut(
        sorted_chars,
        norm_densities,
        use_s_curve=config.use_s_curve,
        use_measured_thresholds=config.auto_calibrate_font,
    )

    cell_gray = resize_for_grid(toned_gray, config.width, aspect)
    edge_boost = compute_edge_boost(cell_gray, config.edge_enhancement)

    if config.dither:
        boosted = np.clip(cell_gray.astype(np.float32) / 255.0 + edge_boost, 0.0, 1.0)
        dithered = floyd_steinberg_dither(boosted, max(2, len(sorted_chars)))
        effective_u8 = np.clip(dithered * 255.0, 0, 255).astype(np.uint8)
    else:
        boosted = np.clip(cell_gray.astype(np.float32) + edge_boost * 255.0, 0.0, 255.0)
        effective_u8 = boosted.astype(np.uint8)

    char_indices = lut[effective_u8]
    char_array = np.array(sorted_chars, dtype="<U1")[char_indices]

    if directional:
        mag, angle = compute_sobel_gradients(cell_gray)
        strong = mag >= config.directional_threshold
        if np.any(strong):
            # Map gradient angle in [-pi, pi] to [0, pi) edge orientation.
            # Gradient is perpendicular to edge:
            # angle ~ 0 -> vertical '|'; pi/2 -> horizontal '-'; +pi/4 -> '/'; -pi/4 -> '\'
            deg = (np.degrees(angle) + 180.0) % 180.0
            dir_chars = np.full(char_array.shape, " ", dtype="<U1")
            vert = (deg < 22.5) | (deg >= 157.5)
            slash = (deg >= 22.5) & (deg < 67.5)
            horiz = (deg >= 67.5) & (deg < 112.5)
            bslash = (deg >= 112.5) & (deg < 157.5)
            dir_chars[vert] = "|"
            dir_chars[slash] = "/"
            dir_chars[horiz] = "-"
            dir_chars[bslash] = "\\"
            char_array = np.where(strong, dir_chars, char_array)

    lines = tuple("".join(row) for row in char_array.tolist())
    fg_rgb = _resolve_fg_colors(
        styled_rgb,
        toned_gray,
        norm_densities,
        char_indices,
        config.width,
        aspect,
        config,
    )
    return lines, fg_rgb, None


def _render_half_block(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    if config.color_mode == "none":
        hi_gray = resize_for_grid(toned_gray, config.width, aspect, vertical_multiplier=2)
        if config.dither:
            bits = (floyd_steinberg_dither(hi_gray / 255.0, 2) >= 0.5).astype(np.uint8)
        else:
            bits = (hi_gray >= 128).astype(np.uint8)
        top = bits[0::2, :]
        bot = bits[1::2, :]
        # (top, bot): (0,0)->' ', (0,1)->'▄', (1,0)->'▀', (1,1)->'█'
        glyphs = np.array([" ", "▄", "▀", "█"], dtype="<U1")
        char_array = glyphs[top * 2 + bot]
        lines = tuple("".join(row) for row in char_array.tolist())
        return lines, None, None

    hi_lum = resize_for_grid(toned_gray, config.width, aspect, vertical_multiplier=2)
    if config.color_mode == "true_color":
        if config.dither:
            hi_lum = np.clip(
                floyd_steinberg_dither(hi_lum.astype(np.float32) / 255.0, 8) * 255.0, 0, 255
            ).astype(np.uint8)
        hi_rgb_src = resize_for_grid(styled_rgb, config.width, aspect, vertical_multiplier=2)
        hi_rgb = _apply_luminance_transfer(hi_rgb_src, hi_lum)
    else:
        if config.dither:
            stops_n = max(2, len(COLOR_PALETTES.get(config.color_palette, (0, 1))))
            levels = stops_n if not config.smooth_palette else max(8, stops_n * 2)
            hi_lum = np.clip(
                floyd_steinberg_dither(hi_lum.astype(np.float32) / 255.0, levels) * 255.0,
                0,
                255,
            ).astype(np.uint8)
        hi_rgb = map_palette_colors(hi_lum, config.color_palette, smooth=config.smooth_palette)

    fg_rgb = hi_rgb[0::2, :, :].copy()
    bg_rgb = hi_rgb[1::2, :, :].copy()
    grid_h, grid_w = fg_rgb.shape[:2]
    row_str = "▀" * grid_w
    lines = tuple(row_str for _ in range(grid_h))
    return lines, fg_rgb, bg_rgb


def _render_braille(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    hi_gray = resize_for_grid(
        toned_gray,
        config.width,
        aspect,
        vertical_multiplier=4,
        horizontal_multiplier=2,
    )
    if config.dither:
        bits = (floyd_steinberg_dither(hi_gray / 255.0, 2) >= 0.5).astype(np.int32)
    else:
        bits = (hi_gray >= 128).astype(np.int32)

    grid_h = bits.shape[0] // 4
    grid_w = bits.shape[1] // 2
    cells = bits[: grid_h * 4, : grid_w * 2].reshape(grid_h, 4, grid_w, 2).transpose(0, 2, 1, 3)
    codes = 0x2800 + np.sum(cells * _BRAILLE_WEIGHTS[None, None, :, :], axis=(2, 3))
    lines = tuple("".join(map(chr, row)) for row in codes.tolist())

    fg_rgb = _resolve_fg_colors(
        styled_rgb,
        toned_gray,
        None,
        None,
        config.width,
        aspect,
        config,
    )
    return lines, fg_rgb, None


def _render_quadrant(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    hi_lum = resize_for_grid(
        toned_gray,
        config.width,
        aspect,
        vertical_multiplier=2,
        horizontal_multiplier=2,
    )
    grid_h = hi_lum.shape[0] // 2
    grid_w = hi_lum.shape[1] // 2

    if config.color_mode == "none":
        if config.dither:
            bits = (
                floyd_steinberg_dither(hi_lum.astype(np.float32) / 255.0, 2) >= 0.5
            ).astype(np.int32)
        else:
            bits = (hi_lum >= 128).astype(np.int32)
        mask = (
            bits[0::2, 0::2]
            | (bits[0::2, 1::2] << 1)
            | (bits[1::2, 0::2] << 2)
            | (bits[1::2, 1::2] << 3)
        )
        lines = tuple("".join(row) for row in _QUADRANT_GLYPHS[mask].tolist())
        return lines, None, None

    if config.color_mode == "true_color":
        if config.dither:
            hi_lum = np.clip(
                floyd_steinberg_dither(hi_lum.astype(np.float32) / 255.0, 8) * 255.0,
                0,
                255,
            ).astype(np.uint8)
        hi_rgb_src = resize_for_grid(
            styled_rgb,
            config.width,
            aspect,
            vertical_multiplier=2,
            horizontal_multiplier=2,
        )
        hi_rgb = _apply_luminance_transfer(hi_rgb_src, hi_lum)
    else:
        if config.dither:
            stops_n = max(2, len(COLOR_PALETTES.get(config.color_palette, (0, 1))))
            levels = stops_n if not config.smooth_palette else max(8, stops_n * 2)
            hi_lum = np.clip(
                floyd_steinberg_dither(hi_lum.astype(np.float32) / 255.0, levels) * 255.0,
                0,
                255,
            ).astype(np.uint8)
        hi_rgb = map_palette_colors(hi_lum, config.color_palette, smooth=config.smooth_palette)

    lum_cells = (
        hi_lum.astype(np.float32)
        .reshape(grid_h, 2, grid_w, 2)
        .transpose(0, 2, 1, 3)
        .reshape(grid_h, grid_w, 4)
    )
    rgb_cells = (
        hi_rgb.astype(np.float32)
        .reshape(grid_h, 2, grid_w, 2, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(grid_h, grid_w, 4, 3)
    )

    cell_mean = lum_cells.mean(axis=2, keepdims=True)
    is_flat = (lum_cells.max(axis=2, keepdims=True) - lum_cells.min(axis=2, keepdims=True)) < 1.0
    active = np.where(is_flat, cell_mean >= 128.0, lum_cells >= cell_mean)

    mask = (active.astype(np.int32) * _QUADRANT_WEIGHTS).sum(axis=2)
    lines = tuple(map("".join, _QUADRANT_GLYPHS[mask].tolist()))

    active_f = active.astype(np.float32)
    inactive_f = 1.0 - active_f
    act_cnt = active_f.sum(axis=2, keepdims=True)
    inact_cnt = 4.0 - act_cnt
    cell_mean_rgb = rgb_cells.mean(axis=2)

    fg_mean = np.where(
        act_cnt > 0.0,
        (rgb_cells * active_f[..., None]).sum(axis=2) / np.maximum(act_cnt, 1.0),
        cell_mean_rgb,
    )
    bg_mean = np.where(
        inact_cnt > 0.0,
        (rgb_cells * inactive_f[..., None]).sum(axis=2) / np.maximum(inact_cnt, 1.0),
        cell_mean_rgb,
    )
    fg_rgb = np.clip(np.rint(fg_mean), 0, 255).astype(np.uint8)
    bg_rgb = np.clip(np.rint(bg_mean), 0, 255).astype(np.uint8)
    return lines, fg_rgb, bg_rgb


def _render_box_edge(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    cell_gray = resize_for_grid(toned_gray, config.width, aspect)
    high_th = int(np.clip(config.directional_threshold * 320.0, 35, 220))
    low_th = max(12, high_th // 3)
    edge_mask = cv2.Canny(cell_gray, low_th, high_th) > 0

    padded = np.pad(edge_mask, 1, mode="constant", constant_values=False)
    h, w = edge_mask.shape
    n = padded[0:h, 1 : w + 1].astype(np.int32)
    s = padded[2 : h + 2, 1 : w + 1].astype(np.int32)
    w_nb = padded[1 : h + 1, 0:w].astype(np.int32)
    e = padded[1 : h + 1, 2 : w + 2].astype(np.int32)
    ne = padded[0:h, 2 : w + 2]
    se = padded[2 : h + 2, 2 : w + 2]
    sw = padded[2 : h + 2, 0:w]
    nw = padded[0:h, 0:w]

    mask = n | (e << 1) | (s << 2) | (w_nb << 3)
    edge_chars = _BOX_GLYPHS[mask]
    iso_diag = edge_mask & (mask == 0)
    if np.any(iso_diag):
        slash = ne | sw
        bslash = nw | se
        edge_chars[iso_diag & slash & bslash] = "╳"
        edge_chars[iso_diag & slash & ~bslash] = "╱"
        edge_chars[iso_diag & bslash & ~slash] = "╲"

    char_array = np.full(cell_gray.shape, " ", dtype="<U1")
    if config.dither:
        stipple = floyd_steinberg_dither(cell_gray.astype(np.float32) / 255.0, 3) >= 0.75
        char_array[stipple] = "·"
    char_array = np.where(edge_mask, edge_chars, char_array)
    lines = tuple("".join(row) for row in char_array.tolist())

    if config.color_mode == "none":
        fg_rgb: Optional[np.ndarray] = None
    elif config.color_mode == "true_color":
        lum = (
            np.clip(
                floyd_steinberg_dither(cell_gray.astype(np.float32) / 255.0, 8) * 255.0,
                0,
                255,
            ).astype(np.uint8)
            if config.dither
            else cell_gray
        )
        fg_rgb = _apply_luminance_transfer(
            resize_for_grid(styled_rgb, config.width, aspect),
            lum,
        )
    elif config.color_mode == "palette":
        if config.dither:
            stops_n = max(2, len(COLOR_PALETTES.get(config.color_palette, (0, 1))))
            levels = stops_n if not config.smooth_palette else max(8, stops_n * 2)
            cell_lum = np.clip(
                floyd_steinberg_dither(cell_gray.astype(np.float32) / 255.0, levels) * 255.0,
                0,
                255,
            ).astype(np.uint8)
        else:
            cell_lum = cell_gray
        fg_rgb = map_palette_colors(cell_lum, config.color_palette, smooth=config.smooth_palette)
    else:
        mag, _ = compute_sobel_gradients(cell_gray)
        density_u8 = np.where(
            edge_mask,
            np.clip(0.35 + 0.65 * mag, 0.0, 1.0) * 255.0,
            cell_gray.astype(np.float32) * 0.4,
        ).astype(np.uint8)
        fg_rgb = map_palette_colors(
            density_u8, config.color_palette, smooth=config.smooth_palette
        )

    return lines, fg_rgb, None


def _render_halftone(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    glyphs = _HALFTONE_GLYPHS
    if config.character_set == "custom" and len(set(config.custom_chars)) >= 2:
        sorted_custom, _ = calibrate_characters(
            config.custom_chars,
            font_path=config.font_path,
            auto_calibrate=config.auto_calibrate_font,
        )
        glyphs = np.array(sorted_custom, dtype="<U1")
    return _render_ramp(toned_gray, styled_rgb, aspect, config, glyphs)


def _render_ramp(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
    glyphs: np.ndarray,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    """Pick one glyph per cell from a sparse-to-dense ramp by (dithered) brightness."""
    cell_gray = resize_for_grid(toned_gray, config.width, aspect)
    edge_boost = compute_edge_boost(cell_gray, config.edge_enhancement)
    vals = np.clip(cell_gray.astype(np.float32) / 255.0 + edge_boost, 0.0, 1.0)
    if config.use_s_curve:
        vals = np.where(
            vals < 0.5,
            2.0 * vals * vals,
            1.0 - 2.0 * (1.0 - vals) * (1.0 - vals),
        )

    quant = (
        floyd_steinberg_dither(vals, len(glyphs))
        if config.dither
        else ordered_bayer_dither(vals, len(glyphs))
    )
    indices = np.clip(np.rint(quant * (len(glyphs) - 1)).astype(np.int32), 0, len(glyphs) - 1)
    lines = tuple("".join(row) for row in glyphs[indices].tolist())

    if config.color_mode == "none":
        fg_rgb: Optional[np.ndarray] = None
    elif config.color_mode == "true_color":
        lum = np.clip(quant * 255.0, 0, 255).astype(np.uint8) if config.dither else cell_gray
        fg_rgb = _apply_luminance_transfer(
            resize_for_grid(styled_rgb, config.width, aspect),
            lum,
        )
    elif config.color_mode == "palette":
        lum = np.clip(quant * 255.0, 0, 255).astype(np.uint8) if config.dither else cell_gray
        fg_rgb = map_palette_colors(lum, config.color_palette, smooth=config.smooth_palette)
    else:
        density_u8 = (
            indices.astype(np.float32) / max(1, len(glyphs) - 1) * 255.0
        ).astype(np.uint8)
        fg_rgb = map_palette_colors(
            density_u8, config.color_palette, smooth=config.smooth_palette
        )

    return lines, fg_rgb, None


def _cell_colors(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
    vertical_multiplier: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-cell RGB for colour-intrinsic modes; 'none' falls back to grey tones, never white."""
    lum = resize_for_grid(
        toned_gray, config.width, aspect, vertical_multiplier=vertical_multiplier
    )
    if config.color_mode == "true_color":
        src = resize_for_grid(
            styled_rgb, config.width, aspect, vertical_multiplier=vertical_multiplier
        )
        return _apply_luminance_transfer(src, lum), lum
    if config.color_mode in ("palette", "palette_density"):
        return map_palette_colors(lum, config.color_palette, smooth=config.smooth_palette), lum
    return np.repeat(lum[:, :, None], 3, axis=2), lum


def _posterize(rgb: np.ndarray, levels: int) -> np.ndarray:
    step = 255.0 / max(1, levels - 1)
    return np.clip(np.rint(rgb.astype(np.float32) / step) * step, 0, 255).astype(np.uint8)


def _render_mosaic(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    """Every cell is a square tile in the cell colour, set in darker grout of the same hue."""
    rgb, _ = _cell_colors(toned_gray, styled_rgb, aspect, config)
    if config.dither:
        rgb = _posterize(rgb, 6)
    grout = (rgb.astype(np.float32) * 0.3).astype(np.uint8)
    grid_h, grid_w = rgb.shape[:2]
    row = "■" * grid_w
    return tuple(row for _ in range(grid_h)), rgb, grout


def _render_lego(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    """Posterised brick colours as the cell background, with a lighter raised stud on top."""
    rgb, _ = _cell_colors(toned_gray, styled_rgb, aspect, config)
    brick = _posterize(rgb, 5)
    stud = np.clip(brick.astype(np.float32) * 0.78 + 255.0 * 0.22, 0, 255).astype(np.uint8)
    grid_h, grid_w = brick.shape[:2]
    row = "●" * grid_w
    return tuple(row for _ in range(grid_h)), stud, brick


def _render_pixel(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    """Square pixels (two per cell via the upper half block) in a posterised colour space."""
    hi_rgb, _ = _cell_colors(toned_gray, styled_rgb, aspect, config, vertical_multiplier=2)
    hi = hi_rgb.astype(np.float32)
    if config.dither:
        h, w = hi.shape[:2]
        bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]])
        tile = (bayer[np.arange(h)[:, None] % 4, np.arange(w)[None, :] % 4] / 16.0 - 0.47) * 48.0
        hi = hi + tile[:, :, None]
    hi_rgb = _posterize(np.clip(hi, 0, 255), 5)
    fg_rgb = hi_rgb[0::2, :, :].copy()
    bg_rgb = hi_rgb[1::2, :, :].copy()
    grid_h, grid_w = fg_rgb.shape[:2]
    row = "▀" * grid_w
    return tuple(row for _ in range(grid_h)), fg_rgb, bg_rgb


def _render_dither(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    """1-bit dither at double vertical resolution: Bayer by default, Floyd-Steinberg with dither."""
    hi = resize_for_grid(toned_gray, config.width, aspect, vertical_multiplier=2)
    vals = hi.astype(np.float32) / 255.0
    quant = floyd_steinberg_dither(vals, 2) if config.dither else ordered_bayer_dither(vals, 2)
    bits = (quant >= 0.5).astype(np.int32)
    top = bits[0::2, :]
    bot = bits[1::2, :]
    char_array = _HALF_GLYPHS[top * 2 + bot]
    lines = tuple("".join(row) for row in char_array.tolist())
    grid_h, grid_w = char_array.shape

    if config.color_mode == "none":
        return lines, None, None
    cell_lum = resize_for_grid(toned_gray, config.width, aspect)[:grid_h, :grid_w]
    if config.color_mode == "true_color":
        cell_rgb = resize_for_grid(styled_rgb, config.width, aspect)[:grid_h, :grid_w]
        peak = np.maximum(cell_rgb.max(axis=2, keepdims=True).astype(np.float32), 1.0)
        bright = cell_rgb.astype(np.float32) * (235.0 / peak)
        fg_rgb = np.clip(bright * 0.8 + 255.0 * 0.2, 0, 255).astype(np.uint8)
        return lines, fg_rgb, None
    ink = np.clip(cell_lum.astype(np.float32) * 0.45 + 140.0, 0, 255).astype(np.uint8)
    fg_rgb = map_palette_colors(ink, config.color_palette, smooth=config.smooth_palette)
    paper = map_palette_colors(
        np.zeros((grid_h, grid_w), dtype=np.uint8), config.color_palette, smooth=False
    )
    return lines, fg_rgb, paper


def _render_mixed(
    toned_gray: np.ndarray,
    styled_rgb: np.ndarray,
    aspect: float,
    config: RenderConfig,
) -> Tuple[Tuple[str, ...], Optional[np.ndarray], Optional[np.ndarray]]:
    """Blend glyph pools per cell: strokes on edges, the character ramp on texture,
    halftone dots on flat areas."""
    lines, fg_rgb, _ = _render_char_grid(toned_gray, styled_rgb, aspect, config, directional=True)
    chars = np.array([list(line) for line in lines], dtype="<U1")
    cell_gray = resize_for_grid(toned_gray, config.width, aspect).astype(np.float32)
    cell_gray = cell_gray[: chars.shape[0], : chars.shape[1]]
    mean = cv2.blur(cell_gray, (3, 3))
    sq = cv2.blur(cell_gray * cell_gray, (3, 3))
    std = np.sqrt(np.maximum(sq - mean * mean, 0.0))
    is_stroke = np.isin(chars, ["|", "/", "-", "\\"])
    flat = (std < 9.0) & ~is_stroke
    n = len(_HALFTONE_GLYPHS)
    dot_idx = np.clip(np.rint(cell_gray / 255.0 * (n - 1)).astype(np.int32), 0, n - 1)
    chars = np.where(flat, _HALFTONE_GLYPHS[dot_idx], chars)
    return tuple("".join(row) for row in chars.tolist()), fg_rgb, None



_COLOR_MODE_RENDERERS = {
    "mosaic": _render_mosaic,
    "lego": _render_lego,
    "pixel": _render_pixel,
    "dither": _render_dither,
    "mixed": _render_mixed,
}

def render_image(source: ImageInput, config: Optional[RenderConfig] = None) -> ASCIIRenderResult:
    """Render an image path, PIL Image, or RGB numpy array into an `ASCIIRenderResult`."""
    cfg = config or RenderConfig()
    start = time.perf_counter()

    styled_rgb, toned_gray, aspect, face_box = preprocess_image(source, cfg)

    if cfg.render_mode == "ascii":
        lines, fg_rgb, bg_rgb = _render_char_grid(
            toned_gray, styled_rgb, aspect, cfg, directional=False
        )
    elif cfg.render_mode == "directional":
        lines, fg_rgb, bg_rgb = _render_char_grid(
            toned_gray, styled_rgb, aspect, cfg, directional=True
        )
    elif cfg.render_mode == "half_block":
        lines, fg_rgb, bg_rgb = _render_half_block(toned_gray, styled_rgb, aspect, cfg)
    elif cfg.render_mode == "braille":
        lines, fg_rgb, bg_rgb = _render_braille(toned_gray, styled_rgb, aspect, cfg)
    elif cfg.render_mode == "quadrant":
        lines, fg_rgb, bg_rgb = _render_quadrant(toned_gray, styled_rgb, aspect, cfg)
    elif cfg.render_mode == "box_edge":
        lines, fg_rgb, bg_rgb = _render_box_edge(toned_gray, styled_rgb, aspect, cfg)
    elif cfg.render_mode == "halftone":
        lines, fg_rgb, bg_rgb = _render_halftone(toned_gray, styled_rgb, aspect, cfg)
    elif cfg.render_mode in _RAMP_GLYPHS:
        lines, fg_rgb, bg_rgb = _render_ramp(
            toned_gray, styled_rgb, aspect, cfg, _RAMP_GLYPHS[cfg.render_mode]
        )
    elif cfg.render_mode in _COLOR_MODE_RENDERERS:
        lines, fg_rgb, bg_rgb = _COLOR_MODE_RENDERERS[cfg.render_mode](
            toned_gray, styled_rgb, aspect, cfg
        )
    else:
        raise ValueError(f"Unsupported render_mode: {cfg.render_mode}")

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return ASCIIRenderResult(
        lines=lines,
        fg_rgb=fg_rgb,
        bg_rgb=bg_rgb,
        mode=cfg.render_mode,
        aspect_ratio=aspect,
        elapsed_ms=elapsed_ms,
        face_box=face_box,
    )
