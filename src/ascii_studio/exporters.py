"""Canonical exporters for ASCIIRenderResult: TXT, ANSI 24-bit, HTML, SVG, and PNG/JPEG/WEBP."""

from __future__ import annotations

import html
import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from .calibration import measure_font_metrics, resolve_monospace_font
from .config import ASCIIRenderResult

PathLike = Union[str, Path]

# 2x4 subpixel bit masks matching Unicode Braille (U+2800..U+28FF)
_BRAILLE_DOT_BITS: Tuple[Tuple[int, int], ...] = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


def _write_text_if_requested(content: str, output_path: Optional[PathLike]) -> str:
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(content, encoding="utf-8")
    return content


def export_text(result: ASCIIRenderResult, output_path: Optional[PathLike] = None) -> str:
    """Export plain UTF-8 text."""
    return _write_text_if_requested(result.text, output_path)


def export_ansi(result: ASCIIRenderResult, output_path: Optional[PathLike] = None) -> str:
    """Export 24-bit ANSI TrueColor escape sequence text with run-length optimization."""
    if result.fg_rgb is None and result.bg_rgb is None:
        return _write_text_if_requested(result.text, output_path)

    fg_arr = result.fg_rgb
    bg_arr = result.bg_rgb
    out_lines: List[str] = []

    for y, line in enumerate(result.lines):
        if not line:
            out_lines.append("\x1b[0m")
            continue
        parts: List[str] = []
        last_fg: Optional[Tuple[int, int, int]] = None
        last_bg: Optional[Tuple[int, int, int]] = None
        for fg, bg, text in _iter_color_runs(line, y, fg_arr, bg_arr):
            if fg != last_fg:
                parts.append("\x1b[39m" if fg is None else f"\x1b[38;2;{fg[0]};{fg[1]};{fg[2]}m")
                last_fg = fg
            if bg != last_bg:
                parts.append("\x1b[49m" if bg is None else f"\x1b[48;2;{bg[0]};{bg[1]};{bg[2]}m")
                last_bg = bg
            parts.append(text)
        parts.append("\x1b[0m")
        out_lines.append("".join(parts))

    return _write_text_if_requested("\n".join(out_lines), output_path)


def _row_run_breaks(arr: np.ndarray, y: int, width: int) -> Tuple[List[List[int]], List[int]]:
    """Return (row_rgb_list, change_indices) for row `y` up to `width` using NumPy."""
    row = arr[y, :width]
    row_list: List[List[int]] = row.tolist()
    if width <= 1:
        return row_list, []
    diff = np.any(row[1:] != row[:-1], axis=1)
    return row_list, (np.flatnonzero(diff) + 1).tolist()


def _iter_color_runs(
    line: str,
    y: int,
    fg_rgb: Optional[np.ndarray],
    bg_rgb: Optional[np.ndarray],
):
    """Yield (fg_tuple_or_None, bg_tuple_or_None, substring) merging contiguous same-color cells."""
    n = len(line)
    if n == 0:
        return

    fg_w = min(n, fg_rgb.shape[1]) if (fg_rgb is not None and y < fg_rgb.shape[0]) else 0
    bg_w = min(n, bg_rgb.shape[1]) if (bg_rgb is not None and y < bg_rgb.shape[0]) else 0

    if fg_w == 0 and bg_w == 0:
        yield None, None, line
        return

    fg_list: Optional[List[List[int]]] = None
    bg_list: Optional[List[List[int]]] = None
    breaks = {n}

    if fg_w > 0 and fg_rgb is not None:
        fg_list, fg_breaks = _row_run_breaks(fg_rgb, y, fg_w)
        breaks.update(fg_breaks)
        if fg_w < n:
            breaks.add(fg_w)

    if bg_w > 0 and bg_rgb is not None:
        bg_list, bg_breaks = _row_run_breaks(bg_rgb, y, bg_w)
        breaks.update(bg_breaks)
        if bg_w < n:
            breaks.add(bg_w)

    start = 0
    for end in sorted(breaks):
        if end <= start:
            continue
        fg = (
            (fg_list[start][0], fg_list[start][1], fg_list[start][2])
            if (fg_list is not None and start < fg_w)
            else None
        )
        bg = (
            (bg_list[start][0], bg_list[start][1], bg_list[start][2])
            if (bg_list is not None and start < bg_w)
            else None
        )
        yield fg, bg, line[start:end]
        start = end


def render_html_fragment(result: ASCIIRenderResult) -> str:
    """Return `<pre id="art">...</pre>` HTML fragment with run-merged inline styles."""
    body_lines: List[str] = []
    for y, line in enumerate(result.lines):
        if result.fg_rgb is None and result.bg_rgb is None:
            body_lines.append(html.escape(line))
            continue

        spans: List[str] = []
        for fg, bg, text in _iter_color_runs(line, y, result.fg_rgb, result.bg_rgb):
            escaped = html.escape(text)
            styles: List[str] = []
            if fg is not None:
                styles.append(f"color:#{fg[0]:02x}{fg[1]:02x}{fg[2]:02x}")
            if bg is not None:
                styles.append(f"background:#{bg[0]:02x}{bg[1]:02x}{bg[2]:02x}")
            if styles:
                spans.append(f'<span style="{";".join(styles)}">{escaped}</span>')
            else:
                spans.append(escaped)
        body_lines.append("".join(spans))

    pre_content = "\n".join(body_lines)
    return f'<pre id="art">{pre_content}</pre>'


def export_html(
    result: ASCIIRenderResult,
    output_path: Optional[PathLike] = None,
    title: str = "ASCII Studio Art",
    bg_hex: str = "#0b0d12",
    fg_hex: str = "#e8ecf2",
) -> str:
    """Export standalone responsive HTML with run-merged <span> tags and copy button."""
    fragment = render_html_fragment(result)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title)}</title>
  <style>
    body {{
      margin: 0;
      padding: 24px;
      background: {html.escape(bg_hex)};
      color: {html.escape(fg_hex)};
      font-family: "Consolas", "Cascadia Mono", "DejaVu Sans Mono", "Segoe UI Symbol", monospace;
      display: flex;
      flex-direction: column;
      align-items: center;
    }}
    .toolbar {{
      margin-bottom: 12px;
      display: flex;
      gap: 10px;
      align-items: center;
      font-size: 13px;
      opacity: 0.85;
    }}
    button {{
      background: #1f2937;
      color: #f9fafb;
      border: 1px solid #374151;
      border-radius: 6px;
      padding: 5px 12px;
      cursor: pointer;
      font: inherit;
    }}
    pre {{
      margin: 0;
      font-family: inherit;
      font-size: 9px;
      line-height: 1.05;
      letter-spacing: 0;
      white-space: pre;
      overflow-x: auto;
      max-width: 100%;
    }}
  </style>
</head>
<body>
  <div class="toolbar">
    <span>{result.width}x{result.height} ({html.escape(result.mode)})</span>
    <button onclick="navigator.clipboard.writeText(document.getElementById('art').innerText)">
      Copy Text
    </button>
  </div>
  {fragment}
</body>
</html>
"""
    return _write_text_if_requested(doc, output_path)


def _xml_attr_escape(value: str) -> str:
    """Escape XML special characters including single/double quotes for attributes."""
    return xml_escape(str(value), {'"': "&quot;", "'": "&apos;"})


def export_svg(
    result: ASCIIRenderResult,
    output_path: Optional[PathLike] = None,
    font_size: int = 12,
    bg_hex: str = "#0b0d12",
    fg_hex: str = "#e8ecf2",
) -> str:
    """Export crisp, infinitely scalable SVG vector ASCII art."""
    cell_w = round(font_size * 0.6, 3)
    line_h = round(font_size * 1.12, 3)
    svg_w = max(1.0, round(result.width * cell_w + 16, 2))
    svg_h = max(1.0, round(result.height * line_h + 16, 2))
    safe_bg_hex = _xml_attr_escape(bg_hex)
    safe_fg_hex = _xml_attr_escape(fg_hex)

    elements: List[str] = [
        f'<rect width="100%" height="100%" fill="{safe_bg_hex}" />'
    ]

    if result.bg_rgb is not None:
        for y, line in enumerate(result.lines):
            x_cursor = 0
            for _, bg, text in _iter_color_runs(line, y, None, result.bg_rgb):
                run_len = len(text)
                if bg is not None:
                    rx = round(8 + x_cursor * cell_w, 2)
                    ry = round(8 + y * line_h, 2)
                    rw = round(run_len * cell_w + 0.3, 2)
                    rh = round(line_h + 0.3, 2)
                    elements.append(
                        f'<rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" '
                        f'fill="#{bg[0]:02x}{bg[1]:02x}{bg[2]:02x}" />'
                    )
                x_cursor += run_len

    elements.append(
        f'<g font-family="Consolas, Cascadia Mono, DejaVu Sans Mono, Segoe UI Symbol, monospace" '
        f'font-size="{font_size}" xml:space="preserve">'
    )
    for y, line in enumerate(result.lines):
        baseline_y = round(8 + y * line_h + font_size * 0.88, 2)
        if result.fg_rgb is None:
            elements.append(
                f'<text x="8" y="{baseline_y}" fill="{safe_fg_hex}">'
                f"{xml_escape(line)}</text>"
            )
        else:
            tspans: List[str] = []
            for fg, _, text in _iter_color_runs(line, y, result.fg_rgb, None):
                fill = (
                    f"#{fg[0]:02x}{fg[1]:02x}{fg[2]:02x}"
                    if fg is not None
                    else safe_fg_hex
                )
                tspans.append(f'<tspan fill="{fill}">{xml_escape(text)}</tspan>')
            elements.append(f'<text x="8" y="{baseline_y}">{"".join(tspans)}</text>')
    elements.append("</g>")

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_w}" height="{svg_h}" '
        f'viewBox="0 0 {svg_w} {svg_h}">\n' + "\n".join(elements) + "\n</svg>\n"
    )
    return _write_text_if_requested(svg, output_path)


# Fonts tried, per glyph, when the main monospace font has no outline for a character
# (Consolas, for example, lacks quadrant blocks and geometric shapes).
_GLYPH_FALLBACK_FONTS: Tuple[str, ...] = (
    "CascadiaMono.ttf",
    "DejaVuSansMono.ttf",
    "seguisym.ttf",
    "NotoSansSymbols2-Regular.ttf",
)


def _glyph_bitmap(font: object, ch: str, size: int) -> bytes:
    img = Image.new("L", (size * 2 + 8, size * 2 + 8), 0)
    ImageDraw.Draw(img).text((4, 4), ch, fill=255, font=font)
    return img.tobytes()


class _GlyphFonts:
    """Pick, per character, the first font that actually has a glyph for it."""

    def __init__(self, primary: object, size: int) -> None:
        self.primary = primary
        self.size = size
        self.loaded: Optional[List[Tuple[object, bytes]]] = None
        self.choice: Dict[str, object] = {}

    def _fonts(self) -> List[Tuple[object, bytes]]:
        if self.loaded is None:
            self.loaded = []
            for font in [self.primary] + [self._load(name) for name in _GLYPH_FALLBACK_FONTS]:
                if font is not None:
                    self.loaded.append((font, _glyph_bitmap(font, "", self.size)))
        return self.loaded

    def _load(self, name: str) -> Optional[object]:
        try:
            return ImageFont.truetype(name, size=self.size)
        except OSError:
            return None

    def get(self, ch: str) -> object:
        if ch not in self.choice:
            pick = self.primary
            if isinstance(self.primary, ImageFont.FreeTypeFont):
                for font, notdef in self._fonts():
                    if _glyph_bitmap(font, ch, self.size) != notdef:
                        pick = font
                        break
            self.choice[ch] = pick
        return self.choice[ch]


def _draw_braille_cell(
    draw: ImageDraw.ImageDraw,
    codepoint: int,
    x0: int,
    y0: int,
    cell_w: int,
    line_h: int,
    fill: Union[str, Tuple[int, int, int]],
) -> None:
    """Render a Unicode Braille cell (U+2800..U+28FF) using direct 2x4 subpixel dots."""
    mask = codepoint - 0x2800
    if mask <= 0:
        return
    sub_w = cell_w / 2.0
    sub_h = line_h / 4.0
    radius = max(0.5, min(sub_w * 0.34, sub_h * 0.34))
    max_x = x0 + max(0, cell_w - 1)
    max_y = y0 + max(0, line_h - 1)
    for row in range(4):
        bit_row = _BRAILLE_DOT_BITS[row]
        cy = y0 + (row + 0.5) * sub_h
        for col in range(2):
            if mask & bit_row[col]:
                cx = x0 + (col + 0.5) * sub_w
                bx0 = max(x0, min(max_x, int(round(cx - radius))))
                by0 = max(y0, min(max_y, int(round(cy - radius))))
                bx1 = max(bx0, min(max_x, int(round(cx + radius)) - 1))
                by1 = max(by0, min(max_y, int(round(cy + radius)) - 1))
                if bx1 - bx0 <= 1 and by1 - by0 <= 1:
                    draw.rectangle([bx0, by0, bx1, by1], fill=fill)
                else:
                    draw.ellipse([bx0, by0, bx1, by1], fill=fill)


def render_to_pil_image(
    result: ASCIIRenderResult,
    font_size: int = 12,
    bg_color: str = "#0b0d12",
    fg_color: str = "#ffffff",
    font_path: Optional[str] = None,
    padding: int = 8,
) -> Image.Image:
    """Render `ASCIIRenderResult` to a PIL RGB Image using calibrated monospace font metrics."""
    if not result.lines:
        return Image.new("RGB", (64, 64), bg_color)

    font = resolve_monospace_font(font_path, size=font_size)
    cell_w_f, line_h_f, _ = measure_font_metrics(font_path, size=font_size)
    cell_w = max(1, int(round(cell_w_f)))
    line_h = max(1, int(round(line_h_f)))

    max_cols = max((len(line) for line in result.lines), default=0)
    cols = max(result.width, max_cols)
    img_w = max(1, cols * cell_w + padding * 2)
    img_h = max(1, result.height * line_h + padding * 2)

    img = Image.new("RGB", (img_w, img_h), bg_color)
    draw = ImageDraw.Draw(img)

    if result.bg_rgb is not None:
        for y, line in enumerate(result.lines):
            y0 = padding + y * line_h
            x_cursor = 0
            for _, bg, text in _iter_color_runs(line, y, None, result.bg_rgb):
                run_len = len(text)
                if bg is not None and run_len > 0:
                    x0 = padding + x_cursor * cell_w
                    x1 = max(x0, padding + (x_cursor + run_len) * cell_w - 1)
                    y1 = max(y0, y0 + line_h - 1)
                    draw.rectangle([x0, y0, x1, y1], fill=bg)
                x_cursor += run_len

    default_fg_rgb: Tuple[int, int, int] = (
        ImageColor.getrgb(fg_color)[:3] if isinstance(fg_color, str) else fg_color
    )
    has_getlength = hasattr(font, "getlength")
    glyph_fonts = _GlyphFonts(font, font_size)
    glyph_masks: Dict[str, Optional[Tuple[Image.Image, int, int]]] = {}
    braille_masks: Dict[int, Optional[Image.Image]] = {}
    mask_pad = 4
    canvas_w = cell_w + mask_pad * 2
    canvas_h = line_h + mask_pad * 2

    for y, line in enumerate(result.lines):
        y0 = padding + y * line_h
        x_cursor = 0
        for fg, _, text in _iter_color_runs(line, y, result.fg_rgb, None):
            fill_rgb: Tuple[int, int, int] = fg if fg is not None else default_fg_rgb
            for ch in text:
                if ch != " ":
                    code = ord(ch)
                    x0 = padding + x_cursor * cell_w
                    if 0x2800 <= code <= 0x28FF:
                        b_mask = braille_masks.get(code)
                        if code not in braille_masks:
                            if code == 0x2800:
                                b_mask = None
                            else:
                                b_img = Image.new("L", (cell_w, line_h), 0)
                                b_draw = ImageDraw.Draw(b_img)
                                _draw_braille_cell(b_draw, code, 0, 0, cell_w, line_h, 255)
                                b_mask = b_img
                            braille_masks[code] = b_mask
                        if b_mask is not None:
                            img.paste(fill_rgb, (x0, y0), b_mask)
                    else:
                        if ch not in glyph_masks:
                            g_font = glyph_fonts.get(ch)
                            if has_getlength:
                                adv = float(g_font.getlength(ch))
                            else:
                                bbox = g_font.getbbox(ch)
                                adv = float(max(1, bbox[2] - bbox[0])) if bbox else float(cell_w)
                            x_off = max(0.0, (cell_w - adv) * 0.5)
                            g_img = Image.new("L", (canvas_w, canvas_h), 0)
                            g_draw = ImageDraw.Draw(g_img)
                            g_draw.text((mask_pad + x_off, mask_pad), ch, fill=255, font=g_font)
                            g_bbox = g_img.getbbox()
                            if g_bbox is None:
                                glyph_masks[ch] = None
                            else:
                                glyph_masks[ch] = (
                                    g_img.crop(g_bbox),
                                    g_bbox[0] - mask_pad,
                                    g_bbox[1] - mask_pad,
                                )
                        entry = glyph_masks[ch]
                        if entry is not None:
                            g_mask, dx, dy = entry
                            img.paste(fill_rgb, (x0 + dx, y0 + dy), g_mask)
                x_cursor += 1

    return img


def export_image(
    result: ASCIIRenderResult,
    output_path: PathLike,
    font_size: int = 12,
    bg_color: str = "#0b0d12",
    fg_color: str = "#ffffff",
    font_path: Optional[str] = None,
    image_format: Optional[str] = None,
) -> Image.Image:
    """Render `ASCIIRenderResult` and save as PNG/JPEG/WEBP."""
    img = render_to_pil_image(
        result,
        font_size=font_size,
        bg_color=bg_color,
        fg_color=fg_color,
        font_path=font_path,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if image_format is not None:
        norm = image_format.strip().lower().lstrip(".")
        pil_fmt = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP"}.get(
            norm, norm.upper()
        )
        img.save(str(out), format=pil_fmt)
    else:
        img.save(str(out))
    return img


def export_static_bytes(
    result: ASCIIRenderResult,
    fmt: str,
    *,
    title: str = "ASCII Studio Art",
    bg_hex: str = "#0d1117",
    fg_hex: str = "#e6edf3",
    font_size: int = 12,
    font_path: Optional[str] = None,
) -> Tuple[bytes, str]:
    """Serialize `ASCIIRenderResult` to in-memory bytes and return `(raw_bytes, mime_type)`."""
    fmt_norm = fmt.strip().lower().lstrip(".")
    fmt_norm = {"jpeg": "jpg", "ans": "ansi", "htm": "html"}.get(fmt_norm, fmt_norm)

    if fmt_norm == "txt":
        return export_text(result).encode("utf-8"), "text/plain; charset=utf-8"
    if fmt_norm == "ansi":
        return export_ansi(result).encode("utf-8"), "text/plain; charset=utf-8"
    if fmt_norm == "html":
        return (
            export_html(result, title=title, bg_hex=bg_hex, fg_hex=fg_hex).encode("utf-8"),
            "text/html; charset=utf-8",
        )
    if fmt_norm == "svg":
        return (
            export_svg(result, font_size=font_size, bg_hex=bg_hex, fg_hex=fg_hex).encode(
                "utf-8"
            ),
            "image/svg+xml; charset=utf-8",
        )
    if fmt_norm in ("png", "jpg", "webp"):
        img = render_to_pil_image(
            result,
            font_size=font_size,
            bg_color=bg_hex,
            fg_color=fg_hex,
            font_path=font_path,
        )
        buf = io.BytesIO()
        if fmt_norm == "png":
            img.save(buf, format="PNG")
            return buf.getvalue(), "image/png"
        if fmt_norm == "jpg":
            img.save(buf, format="JPEG", quality=92)
            return buf.getvalue(), "image/jpeg"
        img.save(buf, format="WEBP", quality=90)
        return buf.getvalue(), "image/webp"

    raise ValueError(f"Unsupported static export format: {fmt!r}")
