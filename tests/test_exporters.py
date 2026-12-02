import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from ascii_studio.calibration import measure_font_metrics
from ascii_studio.config import ASCIIRenderResult, RenderConfig
from ascii_studio.exporters import (
    export_ansi,
    export_html,
    export_image,
    export_static_bytes,
    export_svg,
    export_text,
    render_html_fragment,
    render_to_pil_image,
)
from ascii_studio.pipeline import make_sample_image
from ascii_studio.renderers import render_image


def _sample_colored_result(mode: str = "half_block"):
    x = np.linspace(0, 255, 80, dtype=np.uint8)
    img = np.stack(
        [
            np.tile(x, (60, 1)),
            np.flipud(np.tile(x, (60, 1))),
            np.full((60, 80), 90, dtype=np.uint8),
        ],
        axis=-1,
    )
    cfg = RenderConfig(width=30, render_mode=mode, color_mode="true_color", crop_to_face=False)
    return render_image(img, cfg)


def test_export_text_and_ansi(tmp_path):
    res = _sample_colored_result("ascii")
    txt_path = tmp_path / "out.txt"
    ans_path = tmp_path / "out.ans"

    txt = export_text(res, txt_path)
    ans = export_ansi(res, ans_path)

    assert txt_path.read_text(encoding="utf-8") == txt
    assert "\x1b[38;2;" in ans
    assert "\x1b[0m" in ans


def test_export_html_is_valid_document_and_merges_runs(tmp_path):
    res = _sample_colored_result("half_block")
    html_path = tmp_path / "out.html"
    doc = export_html(res, html_path)

    assert doc.startswith("<!DOCTYPE html>")
    assert "<pre id=\"art\">" in doc
    assert "background:#" in doc
    assert html_path.exists()


def test_export_svg_is_well_formed_xml(tmp_path):
    res = _sample_colored_result("ascii")
    svg_path = tmp_path / "out.svg"
    svg_str = export_svg(res, svg_path)

    root = ET.fromstring(svg_str)
    assert root.tag.endswith("svg")
    assert svg_path.exists()


def test_export_image_creates_colored_png(tmp_path):
    res = _sample_colored_result("half_block")
    png_path = tmp_path / "out.png"
    img = export_image(res, png_path, font_size=10)

    assert png_path.exists()
    reloaded = Image.open(png_path)
    assert reloaded.size == img.size
    assert reloaded.width > 100 and reloaded.height > 40


def test_render_to_pil_braille_not_tofu():
    # Even when font_path is consoles/non-braille, 2x4 subpixel dots render cleanly
    blank = ASCIIRenderResult(lines=("\u2800" * 4,), mode="braille")
    single_dot = ASCIIRenderResult(lines=("\u2801" * 4,), mode="braille")
    full_dots = ASCIIRenderResult(lines=("\u28ff" * 4,), mode="braille")

    arr_blank = np.asarray(render_to_pil_image(blank, font_size=14, font_path="consola.ttf"))
    arr_single = np.asarray(render_to_pil_image(single_dot, font_size=14, font_path="consola.ttf"))
    arr_full = np.asarray(render_to_pil_image(full_dots, font_size=14, font_path="consola.ttf"))

    assert np.array_equal(arr_blank, np.broadcast_to(arr_blank[0, 0], arr_blank.shape))
    assert not np.array_equal(arr_blank, arr_single)
    assert not np.array_equal(arr_single, arr_full)
    # Full braille cell must have much more foreground ink than 1-dot braille cell
    assert int((arr_full != arr_blank).sum()) > int((arr_single != arr_blank).sum()) * 3


def test_render_to_pil_no_horizontal_drift():
    line = "M" * 100
    bg_rgb = np.zeros((1, 100, 3), dtype=np.uint8)
    bg_rgb[0, -1] = (20, 200, 40)
    res = ASCIIRenderResult(lines=(line,), bg_rgb=bg_rgb)

    for font_size in (8, 12, 16):
        cell_w_f, _, _ = measure_font_metrics(size=font_size)
        cell_w = max(1, int(round(cell_w_f)))
        padding = 8
        img = render_to_pil_image(res, font_size=font_size, padding=padding)
        arr = np.asarray(img)
        # Foreground ink (white on dark bg) must reach the 100th column without cumulative drift
        fg_mask = (arr[:, :, 0] > 180) & (arr[:, :, 2] > 180)
        xs = np.where(fg_mask)[1]
        assert xs.size > 0
        rightmost_fg = int(xs.max())
        expected_right_cell_start = padding + 99 * cell_w
        assert expected_right_cell_start <= rightmost_fg <= img.width - padding


def test_exporters_create_missing_parent_dirs(tmp_path):
    res = _sample_colored_result("ascii")
    nested = tmp_path / "a" / "b"
    export_text(res, nested / "out.txt")
    export_ansi(res, nested / "out.ans")
    export_html(res, nested / "out.html")
    export_svg(res, nested / "out.svg")
    export_image(res, nested / "out.png", font_size=10)

    for name in ("out.txt", "out.ans", "out.html", "out.svg", "out.png"):
        assert (nested / name).exists()


def test_render_html_fragment_and_export_static_bytes():
    fg = np.zeros((1, 4, 3), dtype=np.uint8)
    fg[0, :2] = (255, 0, 0)
    fg[0, 2:] = (0, 255, 0)
    res = ASCIIRenderResult(lines=("<&>!",), fg_rgb=fg, mode="ascii")

    frag = render_html_fragment(res)
    assert frag.startswith('<pre id="art">')
    assert frag.endswith("</pre>")
    assert "&lt;&amp;" in frag
    assert "&gt;!" in frag
    assert "color:#ff0000" in frag
    assert "color:#00ff00" in frag

    expected_mimes = {
        "txt": ("text/plain", b"<&>!"),
        "ansi": ("text/plain", b"\x1b[38;2;255;0;0m"),
        "html": ("text/html", b"<!DOCTYPE html>"),
        "svg": ("image/svg+xml", b"<svg"),
        "png": ("image/png", b"\x89PNG"),
        "jpg": ("image/jpeg", b"\xff\xd8\xff"),
        "webp": ("image/webp", b"RIFF"),
    }
    for fmt, (mime_prefix, magic) in expected_mimes.items():
        raw, mime = export_static_bytes(res, fmt)
        assert mime.startswith(mime_prefix)
        assert magic in raw[:64] if fmt in ("png", "jpg", "webp") else (magic in raw)
        if fmt == "webp":
            assert b"WEBP" in raw[:16]

    with pytest.raises(ValueError):
        export_static_bytes(res, "mp4")


def test_export_ansi_and_iter_color_runs_ragged_lines():
    fg = np.full((1, 2, 3), 200, dtype=np.uint8)
    bg = np.full((1, 2, 3), 40, dtype=np.uint8)
    res = ASCIIRenderResult(lines=("ABCDE", "XY"), fg_rgb=fg, bg_rgb=bg, mode="ascii")

    ansi = export_ansi(res)
    assert "ABCDE" in ansi.replace("\x1b[38;2;200;200;200m", "").replace(
        "\x1b[48;2;40;40;40m", ""
    ).replace("\x1b[39m", "").replace("\x1b[49m", "").replace("\x1b[0m", "")
    html_doc = export_html(res)
    assert "ABCDE" in html_doc or "AB" in html_doc
    svg_doc = export_svg(res)
    ET.fromstring(svg_doc)
    pil_img = render_to_pil_image(res, font_size=10)
    assert pil_img.width > 0 and pil_img.height > 0


def test_export_svg_escapes_attribute_quotes_and_prevents_xss():
    bg_payload = '" onload="alert(1)\' data-x="'
    fg_payload = '" onclick="alert(2)\' data-y="'

    mono = ASCIIRenderResult(lines=("AB",), mode="ascii")
    svg_mono = export_svg(mono, bg_hex=bg_payload, fg_hex=fg_payload)
    assert 'onload="alert(1)' not in svg_mono
    assert 'onclick="alert(2)' not in svg_mono
    assert "&quot;" in svg_mono
    assert "&apos;" in svg_mono
    root_mono = ET.fromstring(svg_mono)
    for elem in root_mono.iter():
        assert "onload" not in elem.attrib
        assert "onclick" not in elem.attrib
        assert "data-x" not in elem.attrib
        assert "data-y" not in elem.attrib

    # Also test ragged fg_rgb fallback inside <tspan fill="..."> and export_static_bytes
    fg_partial = np.full((1, 1, 3), 128, dtype=np.uint8)
    colored = ASCIIRenderResult(lines=("AB",), fg_rgb=fg_partial, mode="ascii")
    raw_bytes, mime = export_static_bytes(
        colored, "svg", bg_hex=bg_payload, fg_hex=fg_payload
    )
    assert mime.startswith("image/svg+xml")
    svg_colored = raw_bytes.decode("utf-8")
    assert 'onload="alert(1)' not in svg_colored
    assert 'onclick="alert(2)' not in svg_colored
    root_colored = ET.fromstring(svg_colored)
    for elem in root_colored.iter():
        assert "onload" not in elem.attrib
        assert "onclick" not in elem.attrib


def test_render_to_pil_braille_small_font_no_bleed_and_all_256_distinct():
    for font_size in (6, 8):
        cw_f, lh_f, _ = measure_font_metrics("consola.ttf", font_size)
        cell_w = max(1, int(round(cw_f)))
        line_h = max(1, int(round(lh_f)))
        padding = 8

        pair = ASCIIRenderResult(lines=("\u28ff\u2800",), mode="braille")
        arr = np.asarray(
            render_to_pil_image(
                pair,
                font_size=font_size,
                font_path="consola.ttf",
                bg_color="#000000",
                fg_color="#ffffff",
                padding=padding,
            )
        )
        # Blank right cell (\u2800) and all padding must have zero foreground ink
        blank_cell = arr[padding : padding + line_h, padding + cell_w : padding + 2 * cell_w]
        assert int(blank_cell.sum()) == 0
        assert int(arr[:padding, :].sum()) == 0
        assert int(arr[padding + line_h :, :].sum()) == 0
        assert int(arr[:, :padding].sum()) == 0
        assert int(arr[:, padding + 2 * cell_w :].sum()) == 0

        # All 256 Braille glyphs must remain distinct at this font size
        rendered_cells = set()
        for cp in range(0x2800, 0x2900):
            single = ASCIIRenderResult(lines=(chr(cp),), mode="braille")
            cell_arr = np.asarray(
                render_to_pil_image(
                    single,
                    font_size=font_size,
                    font_path="consola.ttf",
                    bg_color="#000000",
                    fg_color="#ffffff",
                    padding=padding,
                )
            )
            rendered_cells.add(
                cell_arr[padding : padding + line_h, padding : padding + cell_w].tobytes()
            )
        assert len(rendered_cells) == 256


def test_render_to_pil_bg_rgb_exact_cell_bounds_no_overlap_or_padding_bleed():
    bg = np.array(
        [
            [[255, 0, 0], [0, 0, 255]],
            [[0, 255, 0], [255, 255, 0]],
        ],
        dtype=np.uint8,
    )
    fg = np.full((2, 2, 3), 255, dtype=np.uint8)
    res = ASCIIRenderResult(lines=("  ", "  "), fg_rgb=fg, bg_rgb=bg, mode="half_block")

    padding = 8
    for font_size in (8, 12):
        cw_f, lh_f, _ = measure_font_metrics(None, font_size)
        cell_w = max(1, int(round(cw_f)))
        line_h = max(1, int(round(lh_f)))

        arr = np.asarray(
            render_to_pil_image(res, font_size=font_size, bg_color="#000000", padding=padding)
        )

        # Exact cell regions must match their assigned RGB with zero 1px overlap
        c00 = arr[padding : padding + line_h, padding : padding + cell_w]
        c01 = arr[padding : padding + line_h, padding + cell_w : padding + 2 * cell_w]
        c10 = arr[padding + line_h : padding + 2 * line_h, padding : padding + cell_w]
        c11 = arr[
            padding + line_h : padding + 2 * line_h, padding + cell_w : padding + 2 * cell_w
        ]
        assert np.all(c00 == np.array([255, 0, 0], dtype=np.uint8))
        assert np.all(c01 == np.array([0, 0, 255], dtype=np.uint8))
        assert np.all(c10 == np.array([0, 255, 0], dtype=np.uint8))
        assert np.all(c11 == np.array([255, 255, 0], dtype=np.uint8))

        # All 4 padding margins (including right/bottom 1px borders) must stay pure bg_color
        assert int(arr[:padding, :].sum()) == 0
        assert int(arr[padding + 2 * line_h :, :].sum()) == 0
        assert int(arr[:, :padding].sum()) == 0
        assert int(arr[:, padding + 2 * cell_w :].sum()) == 0


@pytest.mark.parametrize(
    "mode,style",
    [
        ("quadrant", "synthwave"),
        ("box_edge", "woodcut"),
        ("halftone", "noir"),
        ("quadrant", "watercolor"),
        ("halftone", "thermal"),
    ],
)
@pytest.mark.parametrize("color_mode", ["none", "true_color"])
def test_new_modes_and_styles_export_all_static_formats(mode, style, color_mode):
    img = make_sample_image("geometric", width=120, height=90)
    res = render_image(
        img,
        RenderConfig(
            width=24,
            render_mode=mode,
            artistic_style=style,
            color_mode=color_mode,
            crop_to_face=False,
        ),
    )

    expected = {
        "txt": ("text/plain", None),
        "ansi": ("text/plain", None),
        "html": ("text/html", b"<!DOCTYPE html>"),
        "svg": ("image/svg+xml", b"<svg"),
        "png": ("image/png", b"\x89PNG"),
        "jpg": ("image/jpeg", b"\xff\xd8\xff"),
        "webp": ("image/webp", b"RIFF"),
    }
    for fmt, (mime_prefix, magic) in expected.items():
        raw, mime = export_static_bytes(res, fmt, font_size=10)
        assert mime.startswith(mime_prefix)
        assert len(raw) > 20
        if magic is not None:
            assert magic in raw[:64] if fmt in ("png", "jpg", "webp") else (magic in raw)
        if fmt == "svg":
            root = ET.fromstring(raw.decode("utf-8"))
            assert root.tag.endswith("svg")
        elif fmt == "ansi" and color_mode == "true_color":
            assert b"\x1b[38;2;" in raw


def test_new_presets_export_html_svg_and_pil():
    img = make_sample_image("portrait_demo", width=120, height=90)
    for preset in (
        "quadrant_hd",
        "blueprint_box",
        "woodcut_print",
        "synthwave_glow",
        "halftone_noir",
    ):
        res = render_image(img, RenderConfig.from_preset(preset, width=28))
        html_doc = export_html(res)
        assert '<pre id="art">' in html_doc
        svg_doc = export_svg(res)
        assert ET.fromstring(svg_doc).tag.endswith("svg")
        pil_img = render_to_pil_image(res, font_size=10)
        assert pil_img.width > 50 and pil_img.height > 30



def test_render_to_pil_falls_back_per_glyph_when_font_lacks_shapes():
    # Consolas has no outline for these shapes; the exporter borrows one from another font
    diamond = ASCIIRenderResult(lines=("◆◢▖◆",), mode="diamond")
    missing = ASCIIRenderResult(lines=("" * 4,), mode="diamond")
    a = np.asarray(render_to_pil_image(diamond, font_size=16, font_path="consola.ttf"))
    b = np.asarray(render_to_pil_image(missing, font_size=16, font_path="consola.ttf"))
    assert not np.array_equal(a, b)  # real shapes, not four missing-glyph boxes
