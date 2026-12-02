"""Reproducible performance benchmark suite for ASCII Studio."""

from __future__ import annotations

import argparse
import io
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ascii_studio.config import RenderConfig  # noqa: E402
from ascii_studio.exporters import (  # noqa: E402
    export_ansi,
    export_html,
    export_svg,
    export_text,
    render_to_pil_image,
)
from ascii_studio.media import render_media_frames  # noqa: E402
from ascii_studio.pipeline import (  # noqa: E402
    apply_artistic_style,
    floyd_steinberg_dither,
    make_sample_image,
    ordered_bayer_dither,
    preprocess_image,
)
from ascii_studio.renderers import render_image  # noqa: E402


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return float(sorted_vals[f])
    return float(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f))


def _measure(
    name: str,
    category: str,
    fn: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    unit_count: float = 1.0,
) -> Dict[str, Any]:
    for _ in range(max(0, warmup)):
        fn()

    samples_ms: List[float] = []
    for _ in range(max(1, iterations)):
        t0 = time.perf_counter()
        fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(max(dt_ms, 1e-4))

    samples_ms.sort()
    min_ms = float(samples_ms[0])
    median_ms = float(statistics.median(samples_ms))
    p95_ms = max(median_ms, _percentile(samples_ms, 95.0))
    throughput_per_sec = (unit_count * 1000.0) / max(median_ms, 1e-6)

    return {
        "name": name,
        "category": category,
        "iterations": len(samples_ms),
        "min_ms": round(min_ms, 4),
        "median_ms": round(median_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "throughput_per_sec": round(throughput_per_sec, 2),
    }


def run_suite(quick: bool = False) -> Dict[str, Any]:
    """Execute the full or quick benchmark suite and return structured results."""
    warmup = 1 if quick else 2
    iters = 3 if quick else 7

    img_w, img_h = (320, 240) if quick else (640, 480)
    grid_w = 80 if quick else 120
    sample_rgb = make_sample_image("portrait_demo", width=img_w, height=img_h)
    dither_input = np.linspace(0.0, 1.0, grid_w * (grid_w // 2), dtype=np.float32).reshape(
        grid_w // 2, grid_w
    )

    records: List[Dict[str, Any]] = []

    # 1. Pipeline
    base_cfg = RenderConfig(width=grid_w, crop_to_face=False)
    records.append(
        _measure(
            "pipeline_preprocess",
            "pipeline",
            lambda: preprocess_image(sample_rgb, base_cfg),
            warmup=warmup,
            iterations=iters,
        )
    )
    records.append(
        _measure(
            "pipeline_floyd_steinberg_dither",
            "pipeline",
            lambda: floyd_steinberg_dither(dither_input, 16),
            warmup=warmup,
            iterations=iters,
        )
    )
    records.append(
        _measure(
            "pipeline_ordered_bayer_dither",
            "pipeline",
            lambda: ordered_bayer_dither(dither_input, 16),
            warmup=warmup,
            iterations=iters,
        )
    )

    # 2. Artistic Styles
    for style_name in ("woodcut", "synthwave", "minimalist", "watercolor", "noir", "thermal"):
        records.append(
            _measure(
                f"style_{style_name}",
                "styles",
                lambda s=style_name: apply_artistic_style(sample_rgb, s),
                warmup=warmup,
                iterations=iters,
            )
        )

    # 3. Render Modes
    for mode_name in (
        "ascii",
        "directional",
        "half_block",
        "braille",
        "quadrant",
        "box_edge",
        "halftone",
    ):
        cfg = RenderConfig(
            width=grid_w,
            render_mode=mode_name,
            color_mode="true_color",
            crop_to_face=False,
        )
        records.append(
            _measure(
                f"render_{mode_name}",
                "renderers",
                lambda c=cfg: render_image(sample_rgb, c),
                warmup=warmup,
                iterations=iters,
            )
        )

    # 4. Exporters
    rendered_tc = render_image(
        sample_rgb,
        RenderConfig(
            width=grid_w,
            render_mode="half_block",
            color_mode="true_color",
            crop_to_face=False,
        ),
    )
    records.append(
        _measure(
            "export_txt",
            "exporters",
            lambda: export_text(rendered_tc),
            warmup=warmup,
            iterations=iters,
        )
    )
    records.append(
        _measure(
            "export_ansi",
            "exporters",
            lambda: export_ansi(rendered_tc),
            warmup=warmup,
            iterations=iters,
        )
    )
    records.append(
        _measure(
            "export_html",
            "exporters",
            lambda: export_html(rendered_tc),
            warmup=warmup,
            iterations=iters,
        )
    )
    records.append(
        _measure(
            "export_svg",
            "exporters",
            lambda: export_svg(rendered_tc),
            warmup=warmup,
            iterations=iters,
        )
    )
    records.append(
        _measure(
            "export_png_pil",
            "exporters",
            lambda: render_to_pil_image(rendered_tc, font_size=10),
            warmup=warmup,
            iterations=iters,
        )
    )

    # 5. Media (multi-frame GIF)
    gif_frames_n = 4 if quick else 8
    with tempfile.TemporaryDirectory() as tmpdir:
        gif_path = Path(tmpdir) / "bench_anim.gif"
        pil_frames = []
        for idx in range(gif_frames_n):
            frame_arr = np.roll(sample_rgb, shift=idx * 8, axis=1)
            if quick:
                frame_arr = frame_arr[::2, ::2]
            pil_frames.append(Image.fromarray(frame_arr))
        buf = io.BytesIO()
        pil_frames[0].save(
            buf,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=80,
            loop=0,
        )
        gif_path.write_bytes(buf.getvalue())

        media_cfg = RenderConfig(
            width=60 if quick else 80,
            render_mode="ascii",
            color_mode="true_color",
            crop_to_face=False,
        )
        records.append(
            _measure(
                "media_gif_render_frames",
                "media",
                lambda: render_media_frames(gif_path, config=media_cfg),
                warmup=1,
                iterations=2 if quick else 4,
                unit_count=float(gif_frames_n),
            )
        )

    return {
        "metadata": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "quick": quick,
            "image_size": [img_w, img_h],
            "grid_width": grid_w,
        },
        "benchmarks": records,
    }


def _format_table(report: Dict[str, Any]) -> str:
    meta = report["metadata"]
    lines = [
        f"ASCII Studio Benchmark Suite (quick={meta['quick']}, "
        f"img={meta['image_size'][0]}x{meta['image_size'][1]}, grid_w={meta['grid_width']})",
        "-" * 86,
        f"{'Benchmark':<34} {'Category':<10} {'Min ms':>9} "
        f"{'Med ms':>9} {'P95 ms':>9} {'Ops/s':>10}",
        "-" * 86,
    ]
    for rec in report["benchmarks"]:
        lines.append(
            f"{rec['name']:<34} {rec['category']:<10} "
            f"{rec['min_ms']:>9.3f} {rec['median_ms']:>9.3f} "
            f"{rec['p95_ms']:>9.3f} {rec['throughput_per_sec']:>10.2f}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ASCII Studio performance benchmarks")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast benchmark pass with smaller inputs and fewer iterations.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON report instead of formatted text table.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output file path to write the benchmark report.",
    )
    args = parser.parse_args(argv)

    report = run_suite(quick=args.quick)
    rendered = json.dumps(report, indent=2) if args.json else _format_table(report)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")

    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
