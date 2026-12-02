import io
import time

import cv2
import numpy as np
import pytest
from PIL import Image

from ascii_studio import media
from ascii_studio.config import ASCIIRenderResult, RenderConfig
from ascii_studio.media import (
    export_ascii_gif,
    export_ascii_html_animation,
    export_ascii_video,
    is_animated_media,
    load_gif_frames,
    load_media_frames,
    load_video_frames,
    play_ascii_in_terminal,
    render_media_frames,
)


def _create_test_gif(path, num_frames: int = 4):
    imgs = []
    for i in range(num_frames):
        arr = np.zeros((48, 64, 3), dtype=np.uint8)
        x0 = i * 10
        arr[12:36, x0 : x0 + 18] = (255, 120 + i * 30, 40)
        imgs.append(Image.fromarray(arr))
    imgs[0].save(
        path,
        save_all=True,
        append_images=imgs[1:],
        duration=80,
        loop=0,
    )


def _create_test_video(path, num_frames: int = 6):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (64, 48)
    )
    try:
        for i in range(num_frames):
            bgr = np.zeros((48, 64, 3), dtype=np.uint8)
            bgr[:, i * 8 : i * 8 + 16] = (40, 200, 255)
            writer.write(bgr)
    finally:
        writer.release()


def test_gif_loading_rendering_and_exports(tmp_path):
    gif_path = tmp_path / "anim.gif"
    _create_test_gif(gif_path, num_frames=4)

    assert is_animated_media(gif_path)
    frames, durs = load_media_frames(gif_path)
    assert len(frames) == 4
    assert len(durs) == 4

    cfg = RenderConfig(
        width=24, render_mode="half_block", color_mode="true_color", crop_to_face=False
    )
    results, out_durs = render_media_frames(gif_path, cfg)
    assert len(results) == 4
    assert len(out_durs) == 4

    out_gif = tmp_path / "ascii.gif"
    export_ascii_gif(results, out_durs, out_gif, font_size=8)
    assert out_gif.exists()
    with Image.open(out_gif) as reloaded:
        assert getattr(reloaded, "n_frames", 1) == 4

    out_html = tmp_path / "anim.html"
    doc = export_ascii_html_animation(results, out_durs, out_html)
    assert out_html.exists()
    assert "renderNext" in doc


def test_video_loading_rendering_and_mp4_export(tmp_path):
    mp4_path = tmp_path / "clip.mp4"
    _create_test_video(mp4_path, num_frames=6)

    assert is_animated_media(mp4_path)
    cfg = RenderConfig(width=24, render_mode="ascii", color_mode="palette", crop_to_face=False)
    results, durs = render_media_frames(mp4_path, cfg, max_frames=4, target_fps=12.0)
    assert len(results) == 4

    out_mp4 = tmp_path / "ascii.mp4"
    export_ascii_video(results, durs, out_mp4, font_size=8)
    assert out_mp4.exists()
    assert out_mp4.stat().st_size > 0


def test_media_exporters_create_missing_parent_dirs(tmp_path):
    results = [
        ASCIIRenderResult(lines=("##", ".."), mode="ascii"),
        ASCIIRenderResult(lines=("..", "##"), mode="ascii"),
    ]
    nested = tmp_path / "deep" / "dir"
    export_ascii_gif(results, [80, 80], nested / "out.gif", font_size=8)
    export_ascii_video(results, [80, 80], nested / "out.mp4", font_size=8)
    export_ascii_html_animation(results, [80, 80], nested / "out.html")

    assert (nested / "out.gif").exists()
    assert (nested / "out.mp4").exists()
    assert (nested / "out.html").exists()


def test_duration_mismatch_handling(tmp_path, monkeypatch):
    results = [
        ASCIIRenderResult(lines=(f"F{i}",), mode="ascii")
        for i in range(4)
    ]

    for bad_durs in ([], [50], [50, 60, 70, 80, 90, 100]):
        gif_p = tmp_path / f"d_{len(bad_durs)}.gif"
        export_ascii_gif(results, bad_durs, gif_p, font_size=8)
        with Image.open(gif_p) as im:
            assert getattr(im, "n_frames", 1) == 4

        doc = export_ascii_html_animation(results, bad_durs)
        assert f"1 / {len(results)}" in doc
        assert "F3<\\/pre>" in doc

        mp4_p = tmp_path / f"d_{len(bad_durs)}.mp4"
        export_ascii_video(results, bad_durs, mp4_p, font_size=8)
        assert mp4_p.exists() and mp4_p.stat().st_size > 0

        fake_out = io.StringIO()
        monkeypatch.setattr(media.sys, "stdout", fake_out)
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        play_ascii_in_terminal(results, bad_durs, loops=1, use_ansi_color=False)
        assert "F3" in fake_out.getvalue()


def test_html_animation_escaping_and_script_safety():
    results = [ASCIIRenderResult(lines=("</script><b>",), mode="ascii")]
    doc = export_ascii_html_animation(
        results,
        [80],
        title="<script>alert(1)</script>",
        bg_hex='";color:red',
        fg_hex="<b>",
    )
    assert "<title>&lt;script&gt;alert(1)&lt;/script&gt;</title>" in doc
    assert '<div id="stage"></div>' in doc
    assert '<pre id="stage">' not in doc
    assert "&quot;;color:red" in doc
    assert "&lt;/script&gt;&lt;b&gt;" in doc
    assert "<\\/pre>" in doc
    assert doc.count("</script>") == 1


def test_gif_disposal_method_2_no_ghosting(tmp_path):
    f0 = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    f0.paste((255, 0, 0, 255), (0, 0, 16, 32))
    f1 = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    f1.paste((0, 255, 0, 255), (16, 0, 32, 32))

    gif_path = tmp_path / "disposal2.gif"
    f0.save(
        gif_path,
        save_all=True,
        append_images=[f1],
        duration=80,
        loop=0,
        disposal=2,
    )
    frames, _ = load_gif_frames(gif_path)
    assert len(frames) == 2
    # Left half of frame 1 must be cleared to black, not ghosted red
    assert int(frames[1][:, :12, 0].max()) < 10
    assert int(frames[1][:, 20:, 1].mean()) > 200


def test_load_media_frames_static_exif_and_max_frames_zero(tmp_path):
    img = Image.new("RGB", (40, 20), (20, 140, 220))
    exif = img.getexif()
    exif[0x0112] = 6
    jpg_path = tmp_path / "rot.jpg"
    img.save(jpg_path, exif=exif)

    frames, durs = load_media_frames(jpg_path)
    assert len(frames) == 1
    assert frames[0].shape[:2] == (40, 20)
    assert durs == [100]

    gif_path = tmp_path / "anim.gif"
    _create_test_gif(gif_path, num_frames=2)
    with pytest.raises(ValueError):
        load_gif_frames(gif_path, max_frames=0)

    mp4_path = tmp_path / "clip.mp4"
    _create_test_video(mp4_path, num_frames=2)
    with pytest.raises(ValueError):
        load_video_frames(mp4_path, max_frames=0)
