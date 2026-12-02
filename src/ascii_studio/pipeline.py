"""Stateless, vectorized NumPy/OpenCV image preprocessing and color mapping pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import COLOR_PALETTES, RenderConfig

ImageInput = Union[str, Path, Image.Image, np.ndarray]

_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None


def _get_face_cascade() -> Optional[cv2.CascadeClassifier]:
    global _FACE_CASCADE
    if _FACE_CASCADE is None:
        try:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            classifier = cv2.CascadeClassifier(cascade_path)
            if not classifier.empty():
                _FACE_CASCADE = classifier
        except Exception:
            _FACE_CASCADE = None
    return _FACE_CASCADE


def _pil_to_rgb_array(pil_img: Image.Image) -> np.ndarray:
    """Apply EXIF orientation and composite any alpha/transparency onto black as RGB uint8."""
    pil_img = ImageOps.exif_transpose(pil_img)
    has_alpha = pil_img.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
        "transparency" in pil_img.info
    )
    if has_alpha:
        rgba = pil_img.convert("RGBA")
        background = Image.new("RGB", rgba.size, (0, 0, 0))
        background.paste(rgba, mask=rgba.split()[3])
        return np.array(background, dtype=np.uint8)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    return np.array(pil_img, dtype=np.uint8)


def load_image_rgb(source: ImageInput) -> np.ndarray:
    """Load an image from path, PIL Image, or ndarray into an EXIF-oriented RGB uint8 array."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
        if arr.ndim == 2:
            return cv2.cvtColor(arr.astype(np.uint8, copy=False), cv2.COLOR_GRAY2RGB)
        channels = arr.shape[2]
        if channels == 0:
            raise ValueError(f"Image array has 0 channels: {arr.shape}")
        if channels == 1:
            return cv2.cvtColor(arr[:, :, 0].astype(np.uint8, copy=False), cv2.COLOR_GRAY2RGB)
        if channels == 2:
            gray = arr[:, :, 0].astype(np.float32)
            alpha = np.clip(arr[:, :, 1].astype(np.float32) / 255.0, 0.0, 1.0)
            comp = np.clip(gray * alpha, 0, 255).astype(np.uint8)
            return np.repeat(comp[:, :, None], 3, axis=2)
        if channels == 4:
            rgb_f = arr[:, :, :3].astype(np.float32)
            alpha = np.clip(arr[:, :, 3:4].astype(np.float32) / 255.0, 0.0, 1.0)
            return np.clip(rgb_f * alpha, 0, 255).astype(np.uint8)
        return arr[:, :, :3].astype(np.uint8, copy=False)

    if isinstance(source, Image.Image):
        return _pil_to_rgb_array(source)

    with Image.open(source) as opened:
        return _pil_to_rgb_array(opened)


def perceptual_luminance(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB image to perceptual grayscale using ITU-R BT.709 luminance weights."""
    if rgb.ndim == 2:
        return rgb.astype(np.uint8, copy=False)
    if rgb.ndim == 3 and rgb.shape[2] == 1:
        return rgb[:, :, 0].astype(np.uint8, copy=False)
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return np.clip(lum, 0, 255).astype(np.uint8)


def detect_and_crop_face(
    rgb: np.ndarray, padding_ratio: float = 0.3
) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
    """Detect the largest frontal face and crop with padding; returns (cropped_rgb, box)."""
    cascade = _get_face_cascade()
    if cascade is None:
        return rgb, None

    gray = perceptual_luminance(rgb)
    img_h, img_w = gray.shape[:2]
    # Minimum face size: 10% of the smaller image dimension to suppress tiny false positives
    min_face = max(30, int(min(img_h, img_w) * 0.10))
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(min_face, min_face),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    if len(faces) == 0:
        return rgb, None

    x, y, w, h = max(faces, key=lambda f: int(f[2]) * int(f[3]))
    pad = int(min(w, h) * padding_ratio)
    x0 = max(0, int(x) - pad)
    y0 = max(0, int(y) - pad)
    x1 = min(rgb.shape[1], int(x + w) + pad)
    y1 = min(rgb.shape[0], int(y + h) + pad)
    return rgb[y0:y1, x0:x1], (x0, y0, x1 - x0, y1 - y0)


def _normalize_rgb_u8(rgb: np.ndarray) -> np.ndarray:
    """Ensure image array is C-contiguous (H, W, 3) uint8 RGB."""
    arr = np.asarray(rgb)
    if (
        arr.ndim == 3
        and arr.shape[2] == 3
        and arr.dtype == np.uint8
        and arr.flags["C_CONTIGUOUS"]
    ):
        return arr

    if arr.size == 0:
        if arr.ndim >= 2:
            return np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
        return np.zeros((0, 0, 3), dtype=np.uint8)

    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    elif arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif channels == 2:
            arr = np.repeat(arr[:, :, :1], 3, axis=2)
        elif channels > 3:
            arr = arr[:, :, :3]
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _build_rgb_lut(stops: Sequence[Tuple[float, Tuple[int, int, int]]]) -> np.ndarray:
    """Build a 256x3 uint8 RGB lookup table from normalized [0..1] color stops."""
    xs = np.array([float(s[0]) for s in stops], dtype=np.float32)
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    cols = [np.interp(t, xs, [float(s[1][c]) for s in stops]) for c in range(3)]
    return np.ascontiguousarray(np.clip(np.stack(cols, axis=-1), 0, 255).astype(np.uint8))


_WOODCUT_LUT = _build_rgb_lut([(0.0, (18, 14, 12)), (1.0, (244, 236, 220))])
_SYNTHWAVE_LUT = _build_rgb_lut(
    [
        (0.0, (16, 10, 48)),
        (0.38, (135, 18, 145)),
        (0.68, (255, 42, 165)),
        (0.88, (0, 225, 255)),
        (1.0, (255, 215, 110)),
    ]
)
_NOIR_LUT = _build_rgb_lut(
    [(0.0, (0, 0, 0)), (0.5, (118, 124, 134)), (1.0, (238, 245, 255))]
)
_t_noir = np.clip((np.linspace(0.0, 1.0, 256, dtype=np.float32) - 0.10) / 0.85, 0.0, 1.0)
_NOIR_CURVE = np.power(_t_noir * _t_noir * (3.0 - 2.0 * _t_noir), 1.15).astype(np.float32)
_THERMAL_LUT = _build_rgb_lut(
    [
        (0.0, (20, 12, 72)),
        (0.33, (145, 22, 88)),
        (0.58, (225, 48, 32)),
        (0.82, (255, 175, 25)),
        (1.0, (255, 252, 240)),
    ]
)
_wc_x = np.arange(256, dtype=np.float32)
_WC_S_LUT = np.clip(_wc_x * 1.32, 0, 255).astype(np.uint8)
_WC_V_LUT = np.clip(_wc_x + 16.0 * np.sin(np.pi * (_wc_x / 255.0)), 0, 255).astype(np.uint8)


def apply_artistic_style(rgb: np.ndarray, style: str) -> np.ndarray:
    """Apply artistic filter to an RGB uint8 image without channel-order bugs."""
    rgb = _normalize_rgb_u8(rgb)
    if rgb.size == 0:
        return rgb

    if style == "photorealistic":
        return rgb

    if style == "sketch":
        gray = perceptual_luminance(rgb)
        edges = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
        )
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

    if style == "painting":
        return cv2.bilateralFilter(rgb, 15, 80, 80)

    if style == "comic":
        gray = perceptual_luminance(rgb)
        edges = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 7, 7
        )
        edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
        bilateral = cv2.bilateralFilter(rgb, 9, 200, 200)
        return cv2.bitwise_and(bilateral, edges_rgb)

    if style == "vintage":
        # Proper RGB sepia matrix (Row 0 -> R, Row 1 -> G, Row 2 -> B)
        sepia_rgb = np.array(
            [
                [0.393, 0.769, 0.189],
                [0.349, 0.686, 0.168],
                [0.272, 0.534, 0.131],
            ],
            dtype=np.float32,
        )
        transformed = rgb.astype(np.float32) @ sepia_rgb.T
        return np.clip(transformed, 0, 255).astype(np.uint8)

    if style == "cyberpunk":
        blur = cv2.GaussianBlur(rgb, (15, 15), 0)
        boosted = cv2.addWeighted(rgb, 1.5, blur, -0.5, 0)
        # Boost magenta/cyan separation subtly
        hsv = cv2.cvtColor(boosted, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.35, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    if style == "minimalist":
        h, w = rgb.shape[:2]
        if rgb.size == 0 or h * w <= 8:
            return rgb.copy()
        # Downscale for fast deterministic k-means if large
        max_dim = 240
        scale = min(1.0, max_dim / max(h, w))
        sample_img = (
            cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))))
            if scale < 1.0
            else rgb
        )
        data = sample_img.reshape((-1, 3)).astype(np.float32)
        k = min(8, data.shape[0])
        if k <= 1:
            return rgb.copy()
        # Thread-safe deterministic luminance-quantile seeds
        lum = 0.2126 * data[:, 0] + 0.7152 * data[:, 1] + 0.0722 * data[:, 2]
        order = np.argsort(lum, kind="mergesort")
        seed_idx = order[np.linspace(0, len(order) - 1, k, dtype=np.int32)]
        seed_centers = data[seed_idx]
        seed_norm2 = 0.5 * np.sum(seed_centers * seed_centers, axis=1)
        init_labels = (
            np.argmin(seed_norm2[None, :] - data @ seed_centers.T, axis=1)
            .astype(np.int32)
            .reshape(-1, 1)
        )
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        _, _, centers = cv2.kmeans(
            data, k, init_labels, criteria, 1, cv2.KMEANS_USE_INITIAL_LABELS
        )
        # Assign every full-res pixel in bounded chunks using 0.5*||c||^2 - x@c.T
        full_flat_u8 = rgb.reshape((-1, 3))
        centers_f32 = centers.astype(np.float32, copy=False)
        centers_u8 = np.clip(centers_f32, 0, 255).astype(np.uint8)
        center_norm2 = 0.5 * np.sum(centers_f32 * centers_f32, axis=1)
        out_flat = np.empty_like(full_flat_u8)
        chunk_size = 262_144
        for start in range(0, full_flat_u8.shape[0], chunk_size):
            end = min(start + chunk_size, full_flat_u8.shape[0])
            chunk = full_flat_u8[start:end].astype(np.float32)
            nearest = np.argmin(center_norm2[None, :] - chunk @ centers_f32.T, axis=1)
            out_flat[start:end] = centers_u8[nearest]
        return out_flat.reshape(rgb.shape)

    if style == "abstract":
        rows, cols = rgb.shape[:2]
        if rows < 2 or cols < 2:
            return rgb.copy()
        src_points = np.float32([[0, 0], [cols - 1, 0], [0, rows - 1], [cols - 1, rows - 1]])
        dst_points = np.float32(
            [[0, rows * 0.1], [cols * 0.9, 0], [cols * 0.1, rows * 0.9], [cols, rows * 0.8]]
        )
        matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        return cv2.warpPerspective(rgb, matrix, (cols, rows))

    if style == "woodcut":
        gray = perceptual_luminance(rgb)
        smooth = cv2.bilateralFilter(gray, 9, 60, 60)
        bands = np.zeros_like(smooth, dtype=np.uint8)
        bands[smooth >= 55] = 85
        bands[smooth >= 125] = 175
        bands[smooth >= 195] = 245
        contours = cv2.adaptiveThreshold(
            smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 6
        )
        contours = cv2.erode(contours, np.ones((2, 2), dtype=np.uint8), iterations=1)
        return _WOODCUT_LUT[np.minimum(bands, contours)]

    if style == "synthwave":
        h = rgb.shape[0]
        lum = perceptual_luminance(rgb)
        toned = _SYNTHWAVE_LUT[lum]
        hi = cv2.subtract(toned, (110, 110, 110, 0))
        glow = cv2.GaussianBlur(hi, (0, 0), sigmaX=3.5)
        out = cv2.addWeighted(toned, 1.0, glow, 0.55, 0)
        if h >= 2:
            out[1::2] = ((out[1::2].astype(np.uint16) * 196) >> 8).astype(np.uint8)
        return out

    if style == "watercolor":
        h, w = rgb.shape[:2]
        max_dim = max(h, w)
        if max_dim > 640:
            scale = 640.0 / float(max_dim)
            small = cv2.resize(
                rgb,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            work = cv2.bilateralFilter(small, 7, 65, 65)
            work = cv2.bilateralFilter(work, 7, 65, 65)
            pigment = cv2.resize(work, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            work = cv2.bilateralFilter(rgb, 7, 65, 65)
            pigment = cv2.bilateralFilter(work, 7, 65, 65)
        hsv = cv2.cvtColor(pigment, cv2.COLOR_RGB2HSV)
        hsv[:, :, 1] = _WC_S_LUT[hsv[:, :, 1]]
        hsv[:, :, 2] = _WC_V_LUT[hsv[:, :, 2]]
        washed = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        p_gray = perceptual_luminance(pigment)
        gx = cv2.Sobel(p_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(p_gray, cv2.CV_32F, 0, 1, ksize=3)
        wet = np.clip(np.hypot(gx, gy) * (1.0 / 260.0), 0.0, 0.65)
        keep_q8 = np.clip(np.round((1.0 - wet) * 256.0), 0, 256).astype(np.uint16)[:, :, None]
        return np.clip((washed.astype(np.uint16) * keep_q8) >> 8, 0, 255).astype(np.uint8)

    if style == "noir":
        h, w = rgb.shape[:2]
        lum = perceptual_luminance(rgb)
        chiaro = _NOIR_CURVE[lum]
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32) if w > 1 else np.zeros(1, dtype=np.float32)
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32) if h > 1 else np.zeros(1, dtype=np.float32)
        vignette = np.clip(1.0 - 0.48 * (ys[:, None] ** 2 + xs[None, :] ** 2), 0.28, 1.0)
        idx = np.clip(chiaro * vignette * 255.0, 0, 255).astype(np.uint8)
        return _NOIR_LUT[idx]

    if style == "thermal":
        lum = perceptual_luminance(rgb)
        gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3)
        edge_energy = np.clip(np.hypot(gx, gy) * (1.0 / 510.0), 0.0, 1.0)
        heat = np.clip(lum.astype(np.float32) * (0.85 / 255.0) + edge_energy * 0.28, 0.0, 1.0)
        return _THERMAL_LUT[(heat * 255.0).astype(np.uint8)]

    return rgb


_TONE_U8_NORM = np.linspace(0.0, 1.0, 256, dtype=np.float32)


def adjust_tone(
    gray: np.ndarray,
    brightness: float = 0.0,
    contrast: float = 1.0,
    gamma: float = 1.0,
    invert: bool = False,
) -> np.ndarray:
    """Apply brightness, contrast, gamma correction, and optional inversion via 256-entry LUT."""
    has_gamma = abs(gamma - 1.0) > 1e-4
    has_cb = abs(contrast - 1.0) > 1e-4 or abs(brightness) > 1e-4
    if not has_gamma and not has_cb and not invert:
        return gray.astype(np.uint8, copy=False)

    arr = _TONE_U8_NORM
    if has_gamma:
        arr = np.power(arr, 1.0 / gamma)
    if has_cb:
        arr = (arr - 0.5) * contrast + 0.5 + brightness
    arr = np.clip(arr, 0.0, 1.0)
    if invert:
        arr = 1.0 - arr
    lut = (arr * 255.0).astype(np.uint8)
    if gray.dtype == np.uint8:
        return lut[gray]
    return lut[np.clip(gray, 0, 255).astype(np.uint8)]


def enhance_gray(
    gray: np.ndarray,
    clahe_clip_limit: float = 3.0,
    bilateral_d: int = 9,
    unsharp_strength: float = 1.5,
) -> np.ndarray:
    """Run CLAHE, bilateral denoising, and unsharp masking on grayscale image."""
    out = gray
    if clahe_clip_limit > 1.0:
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip_limit), tileGridSize=(8, 8))
        out = clahe.apply(out)
    if bilateral_d > 0:
        out = cv2.bilateralFilter(out, int(bilateral_d), 75, 75)
    if unsharp_strength > 0.0:
        blurred = cv2.GaussianBlur(out, (0, 0), 1.5)
        out = cv2.addWeighted(out, 1.0 + unsharp_strength, blurred, -unsharp_strength, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_for_grid(
    arr: np.ndarray,
    target_width: int,
    aspect_ratio: float,
    vertical_multiplier: int = 1,
    horizontal_multiplier: int = 1,
) -> np.ndarray:
    """Resize RGB or grayscale array to target character grid dimensions."""
    src_h, src_w = arr.shape[:2]
    grid_w = max(1, int(target_width))
    grid_h = max(1, int(round(grid_w * (src_h / max(1, src_w)) * aspect_ratio)))

    px_w = grid_w * horizontal_multiplier
    px_h = grid_h * vertical_multiplier

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    pil_img = Image.fromarray(arr)
    resized = pil_img.resize((px_w, px_h), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def compute_edge_boost(gray: np.ndarray, edge_strength: float) -> np.ndarray:
    """Compute normalized Canny edge map scaled by edge_strength."""
    if edge_strength <= 0.0:
        return np.zeros(gray.shape, dtype=np.float32)
    edges = cv2.Canny(gray, 50, 150)
    return (edges.astype(np.float32) / 255.0) * float(edge_strength)


def compute_sobel_gradients(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return normalized Sobel gradient magnitude [0..1] and orientation angle [-pi, pi]."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    max_mag = float(mag.max())
    if max_mag > 1e-6:
        mag = mag / max_mag
    angle = np.arctan2(gy, gx)
    return mag, angle


def floyd_steinberg_dither(values_01: np.ndarray, levels: int) -> np.ndarray:
    """Apply Floyd-Steinberg error-diffusion dithering across `levels` uniform steps."""
    if levels <= 1:
        return np.zeros_like(values_01, dtype=np.float32)
    h, w = values_01.shape
    if h == 0 or w == 0:
        return np.zeros_like(values_01, dtype=np.float32)

    buf = values_01.astype(np.float32, copy=False).tolist()
    scale = float(levels - 1)
    inv_scale = 1.0 / scale
    w_last = w - 1
    h_last = h - 1
    k7 = 7.0 / 16.0
    k3 = 3.0 / 16.0
    k5 = 5.0 / 16.0
    k1 = 1.0 / 16.0

    for y in range(h):
        row = buf[y]
        has_next = y < h_last
        next_row = buf[y + 1] if has_next else None
        for x in range(w):
            old = row[x]
            if old < 0.0:
                old = 0.0
            elif old > 1.0:
                old = 1.0
            new = round(old * scale) * inv_scale
            err = old - new
            row[x] = new
            if x < w_last:
                row[x + 1] += err * k7
            if has_next:
                if x > 0:
                    next_row[x - 1] += err * k3
                next_row[x] += err * k5
                if x < w_last:
                    next_row[x + 1] += err * k1

    return np.clip(np.asarray(buf, dtype=np.float32), 0.0, 1.0)


_BAYER_4X4 = (
    (
        np.array(
            [
                [0, 8, 2, 10],
                [12, 4, 14, 6],
                [3, 11, 1, 9],
                [15, 7, 13, 5],
            ],
            dtype=np.float32,
        )
        + 0.5
    )
    / 16.0
) - 0.5


def ordered_bayer_dither(values_01: np.ndarray, levels: int) -> np.ndarray:
    """Apply vectorized 4x4 ordered Bayer dithering across `levels` uniform steps."""
    vals = np.asarray(values_01, dtype=np.float32)
    if levels <= 1:
        return np.zeros_like(vals, dtype=np.float32)
    if vals.size == 0:
        return vals.astype(np.float32, copy=True)
    if vals.ndim != 2:
        raise ValueError(f"Expected 2D array for ordered_bayer_dither, got shape {vals.shape}")

    h, w = vals.shape
    pattern = np.tile(_BAYER_4X4, ((h + 3) // 4, (w + 3) // 4))[:h, :w]
    scale = float(levels - 1)
    perturbed = np.clip(vals + pattern / scale, 0.0, 1.0)
    return np.clip(np.round(perturbed * scale) / scale, 0.0, 1.0).astype(np.float32)


def map_palette_colors(
    luminance: np.ndarray, palette_name: str, smooth: bool = True
) -> np.ndarray:
    """Map grayscale luminance (H, W) -> RGB (H, W, 3) using smooth or quantized palette stops."""
    stops = np.array(
        COLOR_PALETTES.get(palette_name, COLOR_PALETTES["grayscale"]), dtype=np.float32
    )
    if len(stops) == 1:
        return np.broadcast_to(stops[0].astype(np.uint8), (*luminance.shape, 3)).copy()

    t = luminance.astype(np.float32) / 255.0
    if not smooth:
        idx = np.clip((t * (len(stops) - 1)).astype(np.int32), 0, len(stops) - 1)
        return stops[idx].astype(np.uint8)

    scaled = t * (len(stops) - 1)
    low_idx = np.clip(np.floor(scaled).astype(np.int32), 0, len(stops) - 2)
    frac = (scaled - low_idx)[..., None]
    blended = stops[low_idx] * (1.0 - frac) + stops[low_idx + 1] * frac
    return np.clip(blended, 0, 255).astype(np.uint8)


def preprocess_image(
    source: ImageInput, config: RenderConfig
) -> Tuple[np.ndarray, np.ndarray, float, Optional[Tuple[int, int, int, int]]]:
    """Load, optionally face-crop, stylize, and enhance an image according to `config`.

    Returns:
        (styled_rgb, enhanced_gray, resolved_aspect_ratio, face_box)
    """
    from .calibration import measure_font_metrics

    rgb = load_image_rgb(source)
    face_box: Optional[Tuple[int, int, int, int]] = None
    if config.crop_to_face:
        rgb, face_box = detect_and_crop_face(rgb)

    styled_rgb = apply_artistic_style(rgb, config.artistic_style)
    gray = perceptual_luminance(styled_rgb)
    enhanced = enhance_gray(
        gray,
        clahe_clip_limit=config.clahe_clip_limit,
        bilateral_d=config.bilateral_d,
        unsharp_strength=config.unsharp_strength,
    )
    toned = adjust_tone(
        enhanced,
        brightness=config.brightness,
        contrast=config.contrast,
        gamma=config.gamma,
        invert=config.invert,
    )

    if config.aspect_ratio is not None:
        aspect = config.aspect_ratio
    elif config.auto_calibrate_font:
        _, _, aspect = measure_font_metrics(config.font_path)
    else:
        aspect = 0.55

    return styled_rgb, toned, aspect, face_box


SAMPLE_IMAGE_NAMES: Tuple[str, ...] = ("portrait_demo", "gradient_grid", "geometric")


def make_sample_image(
    name: str = "portrait_demo", width: int = 480, height: int = 360
) -> np.ndarray:
    """Generate a deterministic synthetic RGB uint8 sample image with no external assets."""
    if (
        isinstance(width, bool)
        or not isinstance(width, (int, np.integer))
        or width < 1
        or isinstance(height, bool)
        or not isinstance(height, (int, np.integer))
        or height < 1
    ):
        raise ValueError(f"width and height must be positive integers, got ({width!r}, {height!r})")
    if name not in SAMPLE_IMAGE_NAMES:
        raise ValueError(f"Unknown sample image '{name}'. Valid: {SAMPLE_IMAGE_NAMES}")

    w, h = int(width), int(height)
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)
    xv, yv = np.meshgrid(xs, ys)

    if name == "gradient_grid":
        r = 255.0 * xv
        g = 255.0 * yv
        b = 255.0 * (0.5 + 0.5 * np.sin(np.pi * (xv - yv)))
        img = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)
        # Crisp coordinate grid and concentric luminance rings
        step_x = max(8, w // 12)
        step_y = max(8, h // 9)
        img[:, ::step_x] = np.clip(img[:, ::step_x].astype(np.int16) + 55, 0, 255).astype(np.uint8)
        img[::step_y, :] = np.clip(img[::step_y, :].astype(np.int16) - 55, 0, 255).astype(np.uint8)
        cx, cy = w // 2, h // 2
        max_r = max(4, min(w, h) // 3)
        for frac in (0.35, 0.65, 0.95):
            cv2.circle(img, (cx, cy), max(1, int(max_r * frac)), (245, 245, 245), 1, cv2.LINE_AA)
        # Bottom 16-step calibration ramp
        ramp_h = max(4, h // 10)
        if h >= 8:
            steps = np.floor(xs * 16.0).clip(0, 15) * (255.0 / 15.0)
            ramp = np.broadcast_to(steps[None, :, None].astype(np.uint8), (ramp_h, w, 3))
            img[h - ramp_h :, :, :] = ramp
        return img

    if name == "geometric":
        # Sky gradient + sun disc + mountains + architectural diagonal beams
        sky_top = np.array([18.0, 28.0, 62.0], dtype=np.float32)
        sky_bot = np.array([235.0, 128.0, 72.0], dtype=np.float32)
        t = yv[:, :, None]
        canvas = sky_top * (1.0 - t) + sky_bot * t
        img = np.clip(canvas, 0, 255).astype(np.uint8)
        sun_c = (int(w * 0.72), int(h * 0.28))
        sun_r = max(2, min(w, h) // 7)
        cv2.circle(img, sun_c, sun_r, (255, 232, 140), -1, cv2.LINE_AA)
        cv2.circle(img, sun_c, int(sun_r * 1.35), (255, 196, 110), 2, cv2.LINE_AA)

        # Mountain silhouette polygon
        pts_far = np.array(
            [
                [0, h],
                [0, int(h * 0.65)],
                [int(w * 0.22), int(h * 0.42)],
                [int(w * 0.48), int(h * 0.58)],
                [int(w * 0.78), int(h * 0.36)],
                [w, int(h * 0.55)],
                [w, h],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts_far], (42, 52, 82))
        pts_near = np.array(
            [
                [0, h],
                [0, int(h * 0.78)],
                [int(w * 0.30), int(h * 0.60)],
                [int(w * 0.62), int(h * 0.76)],
                [w, int(h * 0.64)],
                [w, h],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [pts_near], (20, 26, 44))

        # Geometric beams & border frame
        cv2.line(img, (0, int(h * 0.15)), (w - 1, int(h * 0.85)), (0, 220, 255), 2, cv2.LINE_AA)
        cv2.line(img, (0, int(h * 0.85)), (w - 1, int(h * 0.15)), (255, 90, 180), 2, cv2.LINE_AA)
        if w >= 12 and h >= 12:
            cv2.rectangle(img, (3, 3), (w - 4, h - 4), (240, 240, 245), 2)
        return img

    # "portrait_demo": radial studio backdrop with stylized rim-lit portrait
    dx = (xv - 0.5) * 1.4
    dy = (yv - 0.42) * 1.4
    radial = np.clip(1.0 - np.sqrt(dx * dx + dy * dy), 0.0, 1.0)
    bg_dark = np.array([16.0, 22.0, 38.0], dtype=np.float32)
    bg_glow = np.array([56.0, 118.0, 142.0], dtype=np.float32)
    img_f = bg_dark + (bg_glow - bg_dark) * (radial[:, :, None] ** 1.3)
    img = np.clip(img_f, 0, 255).astype(np.uint8)

    # Shoulders / coat
    cx = int(w * 0.5)
    cy = int(h * 0.44)
    head_rx = max(2, int(w * 0.17))
    head_ry = max(2, int(h * 0.25))
    cv2.ellipse(
        img, (cx, int(h * 0.94)), (max(3, int(w * 0.34)), max(3, int(h * 0.28))),
        0, 0, 360, (36, 48, 72), -1, cv2.LINE_AA,
    )
    # Neck
    cv2.rectangle(
        img,
        (max(0, cx - head_rx // 3), cy + head_ry // 2),
        (min(w - 1, cx + head_rx // 3), min(h - 1, int(h * 0.78))),
        (205, 152, 122),
        -1,
    )
    # Hair back
    cv2.ellipse(
        img, (cx, cy - max(1, head_ry // 10)),
        (int(head_rx * 1.12), int(head_ry * 1.12)),
        0, 175, 365, (48, 34, 30), -1, cv2.LINE_AA,
    )
    # Head / shaded skin gradient
    head_mask = (((xv - 0.5) / 0.17) ** 2 + ((yv - 0.44) / 0.25) ** 2) <= 1.0
    if np.any(head_mask):
        light = np.clip(0.85 - 0.45 * (xv - 0.42) - 0.25 * (yv - 0.38), 0.35, 1.1)
        skin = np.stack(
            [
                np.clip(236.0 * light, 0, 255),
                np.clip(182.0 * light, 0, 255),
                np.clip(148.0 * light, 0, 255),
            ],
            axis=-1,
        ).astype(np.uint8)
        img[head_mask] = skin[head_mask]
    # Rim highlight & facial features
    cv2.ellipse(img, (cx, cy), (head_rx, head_ry), 0, 120, 240, (255, 224, 195), 2, cv2.LINE_AA)
    eye_dx = max(2, int(head_rx * 0.38))
    eye_y = cy - max(1, int(head_ry * 0.12))
    eye_r = max(1, int(head_rx * 0.11))
    for ex in (cx - eye_dx, cx + eye_dx):
        cv2.circle(img, (ex, eye_y), max(1, eye_r + 1), (248, 248, 250), -1, cv2.LINE_AA)
        cv2.circle(img, (ex, eye_y), eye_r, (36, 48, 70), -1, cv2.LINE_AA)
        cv2.line(
            img,
            (ex - eye_r * 2, eye_y - max(2, eye_r * 2)),
            (ex + eye_r * 2, eye_y - max(2, eye_r * 2)),
            (52, 36, 30),
            max(1, eye_r // 2),
            cv2.LINE_AA,
        )
    # Nose bridge and smile
    cv2.line(
        img,
        (cx, eye_y),
        (cx, cy + max(1, int(head_ry * 0.24))),
        (178, 126, 98),
        max(1, head_rx // 24),
        cv2.LINE_AA,
    )
    cv2.ellipse(
        img,
        (cx, cy + max(2, int(head_ry * 0.44))),
        (max(2, int(head_rx * 0.28)), max(1, int(head_ry * 0.12))),
        0,
        15,
        165,
        (165, 76, 76),
        max(1, head_rx // 18),
        cv2.LINE_AA,
    )
    return img
