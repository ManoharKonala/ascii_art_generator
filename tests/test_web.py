"""Tests for FastAPI Web UI (`ascii_studio.web`) endpoints and CLI launcher."""

from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from ascii_studio import config, pipeline, web
from ascii_studio.renderers import render_image


@pytest.fixture()
def client() -> TestClient:
    return TestClient(web.create_app())


def _make_png_bytes(width: int = 64, height: int = 48, rgba: bool = False) -> bytes:
    channels = 4 if rgba else 3
    arr = np.zeros((height, width, channels), dtype=np.uint8)
    arr[8 : height - 8, 10 : width - 10, 0] = 220
    arr[12 : height - 12, 14 : width - 14, 1] = 150
    arr[:, :, 2] = 90
    if rgba:
        arr[:, :, 3] = 200
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA" if rgba else "RGB").save(buf, format="PNG")
    return buf.getvalue()


def _make_exif_jpeg_bytes(width: int = 48, height: int = 32) -> bytes:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[: height // 2, :, 0] = 240
    arr[height // 2 :, :, 2] = 240
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[0x0112] = 6  # Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _make_animated_gif_bytes(n_frames: int = 3, width: int = 48, height: int = 36) -> bytes:
    frames: List[Image.Image] = []
    for idx in range(n_frames):
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        x0 = (idx * 10) % max(1, width - 12)
        arr[6 : height - 6, x0 : x0 + 12] = (50 + idx * 50, 200, 120)
        frames.append(Image.fromarray(arr, mode="RGB"))
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=[60 + i * 20 for i in range(n_frames)],
        loop=0,
    )
    return buf.getvalue()


def _make_mp4_bytes(tmp_path: Path, n_frames: int = 4, width: int = 48, height: int = 36) -> bytes:
    out_path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        12.0,
        (width, height),
    )
    if not writer.isOpened():
        return b""
    try:
        for idx in range(n_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, idx * 8 : idx * 8 + 12] = (200, 100 + idx * 30, 50)
            writer.write(frame)
    finally:
        writer.release()
    return out_path.read_bytes() if out_path.exists() else b""


def test_web_index_html_is_self_contained(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    html_text = resp.text
    lowered = html_text.lower()
    assert "<!doctype html>" in lowered
    assert "<html" in lowered
    assert "cdn.jsdelivr.net" not in lowered
    assert "unpkg.com" not in lowered
    assert not re.search(r"<(script|link)[^>]+https?://", lowered)
    for expected_id in (
        'id="mode-select"',
        'id="style-select"',
        'id="preset-select"',
        'id="art-viewport"',
        'role="status"',
        'role="alert"',
    ):
        assert expected_id in html_text


def test_web_health_and_dynamic_metadata(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    meta_resp = client.get("/api/metadata")
    assert meta_resp.status_code == 200
    meta = meta_resp.json()

    assert tuple(meta["render_modes"]) == config.RENDER_MODES
    assert tuple(meta["artistic_styles"]) == config.ARTISTIC_STYLES
    assert tuple(meta["color_modes"]) == config.COLOR_MODES
    assert set(meta["color_palettes"]) == set(config.COLOR_PALETTES)
    assert meta["character_sets"] == config.CHARACTER_SETS
    assert meta["presets"] == config.PRESETS
    assert tuple(meta["samples"]) == pipeline.SAMPLE_IMAGE_NAMES
    assert meta["defaults"] == config.RenderConfig().to_dict()


def test_web_sample_preview_endpoint(client: TestClient) -> None:
    for sample_name in pipeline.SAMPLE_IMAGE_NAMES:
        resp = client.get(f"/api/sample/{sample_name}")
        assert resp.status_code == 200
        assert resp.headers.get("content-type") == "image/png"
        with Image.open(io.BytesIO(resp.content)) as im:
            assert im.format == "PNG"
            assert im.size == (480, 360)

    missing = client.get("/api/sample/does_not_exist")
    assert missing.status_code == 404


def test_web_render_static_png_rgba_exif_and_sample(client: TestClient) -> None:
    # Uploaded PNG matches render_image() output verbatim
    png_bytes = _make_png_bytes(64, 48)
    cfg = config.RenderConfig(
        width=28,
        render_mode="half_block",
        artistic_style="photorealistic",
        color_mode="true_color",
        crop_to_face=False,
    )
    with Image.open(io.BytesIO(png_bytes)) as im:
        expected = render_image(pipeline.load_image_rgb(im), cfg)

    resp = client.post(
        "/api/render",
        files={"file": ("test.png", png_bytes, "image/png")},
        data={
            "width": "28",
            "render_mode": "half_block",
            "artistic_style": "photorealistic",
            "color_mode": "true_color",
            "crop_to_face": "false",
        },
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["animated"] is False
    assert payload["text"] == expected.text
    assert "<pre" in payload["html_fragment"]
    assert payload["width"] == 28
    assert payload["height"] == expected.height
    assert payload["elapsed_ms"] >= 0.0

    # RGBA PNG and EXIF-rotated JPEG render cleanly
    for fname, raw, mime in (
        ("rgba.png", _make_png_bytes(48, 36, rgba=True), "image/png"),
        ("exif.jpg", _make_exif_jpeg_bytes(48, 32), "image/jpeg"),
    ):
        r_img = client.post(
            "/api/render",
            files={"file": (fname, raw, mime)},
            data={"width": "20", "crop_to_face": "false"},
        )
        assert r_img.status_code == 200, r_img.text
        assert r_img.json()["width"] == 20

    # Built-in sample with preset and JSON body
    sample_resp = client.post(
        "/api/render",
        data={
            "sample": "portrait_demo",
            "preset": "terminal_halfblock",
            "width": "24",
            "crop_to_face": "false",
        },
    )
    assert sample_resp.status_code == 200, sample_resp.text
    assert sample_resp.json()["mode"] == "half_block"

    json_resp = client.post(
        "/api/render",
        json={"sample": "geometric", "width": 22, "crop_to_face": False},
    )
    assert json_resp.status_code == 200, json_resp.text
    assert json_resp.json()["width"] == 22


def test_web_render_animated_gif_and_mp4(client: TestClient, tmp_path: Path) -> None:
    gif_bytes = _make_animated_gif_bytes(n_frames=4, width=48, height=36)
    resp = client.post(
        "/api/render",
        files={"file": ("anim.gif", gif_bytes, "image/gif")},
        data={
            "width": "20",
            "max_frames": "3",
            "color_mode": "true_color",
            "crop_to_face": "false",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["animated"] is True
    assert len(data["frames"]) == 3
    assert len(data["durations_ms"]) == 3
    assert data["text"] == data["frames"][0]["text"]
    assert "<pre" in data["frames"][0]["html_fragment"]

    mp4_bytes = _make_mp4_bytes(tmp_path)
    if mp4_bytes:
        mp4_resp = client.post(
            "/api/render",
            files={"file": ("clip.mp4", mp4_bytes, "video/mp4")},
            data={"width": "18", "max_frames": "3", "crop_to_face": "false"},
        )
        assert mp4_resp.status_code == 200, mp4_resp.text
        mp4_data = mp4_resp.json()
        assert mp4_data["animated"] is True
        assert 1 <= len(mp4_data["frames"]) <= 3


def test_web_export_all_static_and_animated_formats(
    client: TestClient, tmp_path: Path
) -> None:
    png_bytes = _make_png_bytes(48, 36)
    expected_mimes = {
        "txt": "text/plain",
        "ansi": "text/plain",
        "html": "text/html",
        "svg": "image/svg+xml",
        "png": "image/png",
        "jpg": "image/jpeg",
        "webp": "image/webp",
    }
    for fmt, mime_prefix in expected_mimes.items():
        resp = client.post(
            "/api/export",
            files={"file": ("in.png", png_bytes, "image/png")},
            data={
                "format": fmt,
                "width": "20",
                "color_mode": "true_color",
                "crop_to_face": "false",
            },
        )
        assert resp.status_code == 200, f"{fmt} failed: {resp.text}"
        assert mime_prefix in resp.headers.get("content-type", "")
        assert "attachment;" in resp.headers.get("content-disposition", "")
        if fmt == "html":
            assert "<!DOCTYPE html>" in resp.text
        elif fmt == "svg":
            assert ET.fromstring(resp.text).tag.endswith("svg")
        elif fmt in ("png", "jpg", "webp"):
            with Image.open(io.BytesIO(resp.content)) as im:
                assert im.size[0] > 0

    # Format alias + invert light theme defaults
    alias_resp = client.post(
        "/api/export",
        data={
            "sample": "gradient_grid",
            "format": ".HTM",
            "width": "20",
            "invert": "true",
            "crop_to_face": "false",
        },
    )
    assert alias_resp.status_code == 200
    assert "#f8fafc" in alias_resp.text

    # Animated GIF export formats + frame-0 static export
    gif_bytes = _make_animated_gif_bytes(n_frames=3, width=48, height=36)
    gif_exp = client.post(
        "/api/export",
        files={"file": ("anim.gif", gif_bytes, "image/gif")},
        data={"format": "gif", "width": "18", "crop_to_face": "false"},
    )
    assert gif_exp.status_code == 200
    assert gif_exp.headers.get("content-type") == "image/gif"
    with Image.open(io.BytesIO(gif_exp.content)) as im:
        assert getattr(im, "is_animated", False)

    html_anim = client.post(
        "/api/export",
        files={"file": ("anim.gif", gif_bytes, "image/gif")},
        data={"format": "html-anim", "width": "18", "crop_to_face": "false"},
    )
    assert html_anim.status_code == 200
    assert "const frames =" in html_anim.text

    frame0_png = client.post(
        "/api/export",
        files={"file": ("anim.gif", gif_bytes, "image/gif")},
        data={"format": "png", "width": "18", "crop_to_face": "false"},
    )
    assert frame0_png.status_code == 200
    with Image.open(io.BytesIO(frame0_png.content)) as im:
        assert im.format == "PNG"

    if _make_mp4_bytes(tmp_path):
        for vid_fmt, expected_mime in (("mp4", "video/mp4"), ("avi", "video/x-msvideo")):
            vid_resp = client.post(
                "/api/export",
                files={"file": ("anim.gif", gif_bytes, "image/gif")},
                data={"format": vid_fmt, "width": "18", "crop_to_face": "false"},
            )
            assert vid_resp.status_code == 200, vid_resp.text
            assert vid_resp.headers.get("content-type") == expected_mime
            assert len(vid_resp.content) > 0


def test_web_negative_and_boundary_errors_never_500(client: TestClient) -> None:
    png_bytes = _make_png_bytes(32, 24)

    # Missing file and sample
    assert client.post("/api/render", data={"width": "20"}).status_code in (400, 422)

    # Empty upload
    r_empty = client.post(
        "/api/render",
        files={"file": ("empty.png", b"", "image/png")},
        data={"width": "20"},
    )
    assert r_empty.status_code in (400, 422)

    # Corrupt image, GIF, and video bytes
    for fname, bad_bytes, mime in (
        ("bad.png", b"not-an-image", "image/png"),
        ("bad.gif", b"GIF89a-corrupt", "image/gif"),
        ("bad.mp4", b"not-a-video-stream", "video/mp4"),
    ):
        r_bad = client.post(
            "/api/render",
            files={"file": (fname, bad_bytes, mime)},
            data={"width": "20"},
        )
        assert r_bad.status_code in (400, 422)

    # Invalid configs
    for bad_data in (
        {"sample": "portrait_demo", "width": "2"},
        {"sample": "portrait_demo", "render_mode": "nonexistent_mode"},
        {"sample": "portrait_demo", "gamma": "-1.0"},
        {"sample": "portrait_demo", "dither": "maybe"},
        {"sample": "portrait_demo", "preset": "nonexistent_preset"},
        {"sample": "portrait_demo", "config_json": "{not json"},
        {"sample": "portrait_demo", "max_frames": "0"},
        {"sample": "unknown_sample"},
    ):
        r_cfg = client.post("/api/render", data=bad_data)
        assert r_cfg.status_code in (400, 422)

    # Unsupported export format and static-to-animated mismatch
    r_fmt = client.post(
        "/api/export",
        files={"file": ("in.png", png_bytes, "image/png")},
        data={"format": "pdf", "width": "20"},
    )
    assert r_fmt.status_code in (400, 422)

    for anim_fmt in ("gif", "mp4", "avi", "html-anim"):
        r_anim = client.post(
            "/api/export",
            files={"file": ("in.png", png_bytes, "image/png")},
            data={"format": anim_fmt, "width": "20"},
        )
        assert r_anim.status_code in (400, 422)

    # Invalid hex color
    r_hex = client.post(
        "/api/export",
        data={"sample": "portrait_demo", "format": "html", "bg_hex": "not-a-hex"},
    )
    assert r_hex.status_code == 422


def test_web_launch_and_main_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {}

    def fake_run(app, host: str, port: int, log_level: str = "info") -> None:
        calls["app"] = app
        calls["host"] = host
        calls["port"] = port
        calls["log_level"] = log_level

    opened = []

    class FakeTimer:
        def __init__(self, interval, fn, args=()):
            self.interval = interval
            self.fn = fn
            self.args = args
            self.daemon = False

        def start(self) -> None:
            opened.append((self.interval, self.args, self.daemon))

    monkeypatch.setattr(web.uvicorn, "run", fake_run)
    monkeypatch.setattr(web.threading, "Timer", FakeTimer)

    rc = web.main(["--host", "0.0.0.0", "--port", "8765"])
    assert rc == 0
    assert calls["host"] == "0.0.0.0"
    assert calls["port"] == 8765
    assert opened == [(0.6, ("http://127.0.0.1:8765/",), True)]

    opened.clear()
    rc_no_browser = web.main(["--port", "9000", "--no-browser"])
    assert rc_no_browser == 0
    assert calls["port"] == 9000
    assert opened == []

    with pytest.raises(ValueError):
        web.launch_web(port=0, open_browser=False)

    with pytest.raises(SystemExit) as exc_info:
        web.main(["--port", "70000"])
    assert exc_info.value.code != 0


def test_web_all_render_modes_styles_and_config_precedence(client: TestClient) -> None:
    for mode in config.RENDER_MODES:
        resp = client.post(
            "/api/render",
            data={
                "sample": "geometric",
                "width": "20",
                "render_mode": mode,
                "color_mode": "true_color",
                "crop_to_face": "false",
            },
        )
        assert resp.status_code == 200, f"mode={mode} failed: {resp.text}"
        body = resp.json()
        assert body["mode"] == mode
        assert body["width"] == 20
        assert body["text"]

    # Preset + config_json + explicit field override precedence
    resp_prec = client.post(
        "/api/render",
        data={
            "sample": "portrait_demo",
            "preset": "portrait",
            "config_json": json.dumps({"width": 30, "artistic_style": "synthwave"}),
            "width": "22",
            "crop_to_face": "false",
        },
    )
    assert resp_prec.status_code == 200, resp_prec.text
    prec_cfg = resp_prec.json()["config"]
    assert prec_cfg["width"] == 22
    assert prec_cfg["artistic_style"] == "synthwave"
    assert prec_cfg["render_mode"] == config.PRESETS["portrait"]["render_mode"]


def test_web_config_json_boolean_normalization_and_validation(client: TestClient) -> None:
    base_data = {
        "sample": "gradient_grid",
        "width": "40",
        "character_set": "blocks_pro",
        "crop_to_face": "false",
    }
    r_false = client.post("/api/render", data={**base_data, "dither": "false"})
    r_true = client.post("/api/render", data={**base_data, "dither": "true"})
    assert r_false.status_code == 200
    assert r_true.status_code == 200
    assert r_false.json()["text"] != r_true.json()["text"]

    for false_token in ("false", "0", "no", "off"):
        r_cj = client.post(
            "/api/render",
            data={
                **base_data,
                "config_json": json.dumps({"dither": false_token}),
            },
        )
        assert r_cj.status_code == 200, r_cj.text
        assert r_cj.json()["config"]["dither"] is False
        assert r_cj.json()["text"] == r_false.json()["text"]

    for true_token in ("true", "1", "yes", "on"):
        r_cj_t = client.post(
            "/api/render",
            data={
                **base_data,
                "config_json": json.dumps({"dither": true_token}),
            },
        )
        assert r_cj_t.status_code == 200, r_cj_t.text
        assert r_cj_t.json()["config"]["dither"] is True
        assert r_cj_t.json()["text"] == r_true.json()["text"]

    r_bad = client.post(
        "/api/render",
        data={**base_data, "config_json": json.dumps({"dither": "maybe"})},
    )
    assert r_bad.status_code == 422

    r_bad_int = client.post(
        "/api/render",
        data={**base_data, "config_json": json.dumps({"width": "not-an-int"})},
    )
    assert r_bad_int.status_code == 422


def test_web_json_explicit_null_override_and_non_nullable_rejection(client: TestClient) -> None:
    r_clear = client.post(
        "/api/render",
        json={
            "sample": "portrait_demo",
            "width": 24,
            "crop_to_face": False,
            "config_json": {"aspect_ratio": 0.8, "font_path": "custom.ttf"},
            "aspect_ratio": None,
            "font_path": None,
        },
    )
    assert r_clear.status_code == 200, r_clear.text
    cfg = r_clear.json()["config"]
    assert cfg["aspect_ratio"] is None
    assert cfg["font_path"] is None

    # Absent aspect_ratio does not overwrite config_json
    r_keep = client.post(
        "/api/render",
        json={
            "sample": "portrait_demo",
            "width": 24,
            "crop_to_face": False,
            "config_json": {"aspect_ratio": 0.8},
        },
    )
    assert r_keep.status_code == 200, r_keep.text
    assert r_keep.json()["config"]["aspect_ratio"] == pytest.approx(0.8)

    # Non-nullable fields reject null cleanly with 422
    for field in ("width", "dither", "render_mode", "gamma"):
        r_null = client.post(
            "/api/render",
            json={"sample": "portrait_demo", field: None},
        )
        assert r_null.status_code == 422, f"{field}=None returned {r_null.status_code}"


def test_web_upload_size_cap_decompression_bomb_and_render_error_wrapping(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Chunked upload size cap returns 413
    monkeypatch.setattr(web, "_MAX_UPLOAD_BYTES", 1024)
    r_big = client.post(
        "/api/render",
        files={"file": ("big.png", b"x" * 2048, "image/png")},
        data={"width": "20"},
    )
    assert r_big.status_code == 413

    # DecompressionBombError returns 413 (not 500)
    monkeypatch.setattr(web, "_MAX_UPLOAD_BYTES", 50 * 1024 * 1024)
    png_bytes = _make_png_bytes(64, 48)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    r_bomb = client.post(
        "/api/render",
        files={"file": ("bomb.png", png_bytes, "image/png")},
        data={"width": "20"},
    )
    assert r_bomb.status_code == 413

    # Render exception wrapping returns 422 (not 500)
    def boom_render(*_args, **_kwargs):
        raise RuntimeError("synthetic render error")

    monkeypatch.setattr(web.renderers, "render_image", boom_render)
    r_err = client.post(
        "/api/render",
        data={"sample": "portrait_demo", "width": "20", "crop_to_face": "false"},
    )
    assert r_err.status_code == 422


def test_web_spa_video_preview_badge_and_file_input_reset(client: TestClient) -> None:
    html_text = client.get("/").text
    assert 'id="source-file-badge"' in html_text
    assert "state.uploadedFile && !state.uploadedUrl" in html_text
    assert 'img.removeAttribute("src")' in html_text
    assert 'fileBadge.classList.remove("hidden")' in html_text
    assert html_text.count('ev.target.value = ""') >= 2


