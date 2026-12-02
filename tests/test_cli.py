import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ascii_studio.cli import _resolve_config, build_parser
from ascii_studio.cli import main as cli_main


def _save_sample_png(path: Path) -> None:
    arr = np.zeros((64, 96, 3), dtype=np.uint8)
    arr[16:48, 24:72] = (200, 120, 60)
    Image.fromarray(arr).save(path)


def test_cli_list_presets(capsys):
    rc = cli_main(["--list-presets"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "portrait" in captured.out
    assert "terminal_halfblock" in captured.out


def test_cli_single_image_exports(tmp_path):
    src = tmp_path / "sample.png"
    _save_sample_png(src)

    out_html = tmp_path / "out.html"
    rc = cli_main(
        [
            "--cli",
            "-i",
            str(src),
            "-o",
            str(out_html),
            "--mode",
            "half_block",
            "--color",
            "--width",
            "32",
            "--no-face-crop",
        ]
    )
    assert rc == 0
    assert out_html.exists()
    assert "<!DOCTYPE html>" in out_html.read_text(encoding="utf-8")


def test_cli_batch_directory(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    _save_sample_png(in_dir / "a.png")
    _save_sample_png(in_dir / "b.png")

    rc = cli_main(
        [
            "--cli",
            "--batch",
            "-i",
            str(in_dir),
            "-o",
            str(out_dir),
            "--format",
            "svg",
            "--width",
            "24",
            "--no-face-crop",
        ]
    )
    assert rc == 0
    assert (out_dir / "a.svg").exists()
    assert (out_dir / "b.svg").exists()


def test_art_generator_entrypoint_cli_compat(tmp_path):
    src = tmp_path / "compat.png"
    out = tmp_path / "compat.txt"
    _save_sample_png(src)

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "art_generator.py"),
            "--cli",
            "-i",
            str(src),
            "-o",
            str(out),
            "--width",
            "24",
            "--no-face-crop",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    assert len(out.read_text(encoding="utf-8").splitlines()) > 5


def test_legacy_ultimate_ascii_generator_facade(tmp_path):
    src = tmp_path / "facade.png"
    out_txt = tmp_path / "facade.txt"
    out_png = tmp_path / "facade.png"
    _save_sample_png(src)

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from art_generator import UltimateASCIIGenerator

    gen = UltimateASCIIGenerator()
    ascii_art, colored_html = gen.generate_ultimate_ascii(
        str(src), width=30, enable_color=True, color_palette="fire", crop_to_face=False
    )
    assert ascii_art
    assert "<!DOCTYPE html>" in colored_html

    gen.save_ascii_art(str(out_txt))
    gen.export_as_image(str(out_png), font_size=10)
    assert out_txt.exists()
    assert out_png.exists()


def _save_sample_gif(path: Path, num_frames: int = 2) -> None:
    imgs = []
    for i in range(num_frames):
        arr = np.zeros((32, 48, 3), dtype=np.uint8)
        arr[:, i * 16 : i * 16 + 16] = (40, 200, 120)
        imgs.append(Image.fromarray(arr))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=80, loop=0)


def test_cli_format_mismatch_matrix(tmp_path):
    static_png = tmp_path / "static.png"
    _save_sample_png(static_png)

    # Static image + animated format must fail cleanly and write no file
    for bad_fmt, ext in (("gif", ".gif"), ("mp4", ".mp4")):
        out = tmp_path / f"bad{ext}"
        rc = cli_main(
            ["--cli", "-i", str(static_png), "-o", str(out), "--format", bad_fmt, "--no-face-crop"]
        )
        assert rc != 0
        assert not out.exists()

    # Static binary format without -o must fail cleanly
    rc_no_out = cli_main(["--cli", "-i", str(static_png), "--format", "png", "--no-face-crop"])
    assert rc_no_out != 0

    # Animated GIF + static formats must export frame 0 validly
    anim_gif = tmp_path / "anim.gif"
    _save_sample_gif(anim_gif)
    for fmt, ext in (("png", ".png"), ("svg", ".svg"), ("txt", ".txt"), ("ansi", ".ans")):
        out = tmp_path / f"frame0{ext}"
        rc = cli_main(
            [
                "--cli",
                "-i",
                str(anim_gif),
                "-o",
                str(out),
                "--format",
                fmt,
                "--width",
                "20",
                "--color",
                "--no-face-crop",
            ]
        )
        assert rc == 0
        assert out.exists()
        if fmt == "png":
            with Image.open(out) as im:
                assert im.format == "PNG"
        elif fmt == "svg":
            ET.fromstring(out.read_text(encoding="utf-8"))
        elif fmt == "ansi":
            assert "\x1b[0m" in out.read_text(encoding="utf-8")


def test_cli_webp_format_and_infer(tmp_path):
    src = tmp_path / "src.png"
    _save_sample_png(src)

    out_auto = tmp_path / "auto.webp"
    rc1 = cli_main(
        ["--cli", "-i", str(src), "-o", str(out_auto), "--width", "24", "--no-face-crop"]
    )
    assert rc1 == 0
    with Image.open(out_auto) as im:
        assert im.format == "WEBP"

    out_explicit = tmp_path / "explicit.img"
    rc2 = cli_main(
        [
            "--cli",
            "-i",
            str(src),
            "-o",
            str(out_explicit),
            "--format",
            "webp",
            "--width",
            "24",
            "--no-face-crop",
        ]
    )
    assert rc2 == 0
    with Image.open(out_explicit) as im:
        assert im.format == "WEBP"


def test_cli_preset_color_and_load_config_precedence(tmp_path):
    parser = build_parser()
    args = parser.parse_args(["--preset", "vibrant_painting", "--color"])
    cfg = _resolve_config(args)
    assert cfg.color_mode == "palette"

    override_path = tmp_path / "override.json"
    override_path.write_text(json.dumps({"width": 44, "render_mode": "braille"}), encoding="utf-8")
    args2 = parser.parse_args(["--preset", "portrait", "--load-config", str(override_path)])
    cfg2 = _resolve_config(args2)
    assert cfg2.width == 44
    assert cfg2.render_mode == "braille"

    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text("{not valid json", encoding="utf-8")
    src = tmp_path / "src.png"
    _save_sample_png(src)
    rc_bad = cli_main(["--cli", "-i", str(src), "--load-config", str(bad_cfg)])
    assert rc_bad == 1

    rc_missing = cli_main(["--cli", "-i", str(src), "--load-config", str(tmp_path / "nope.json")])
    assert rc_missing == 1


def test_cli_batch_ignores_subdirectories_with_image_suffix(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    (in_dir / "fake.png").mkdir()
    _save_sample_png(in_dir / "real.png")

    rc = cli_main(
        [
            "--cli",
            "--batch",
            "-i",
            str(in_dir),
            "-o",
            str(out_dir),
            "--width",
            "24",
            "--no-face-crop",
        ]
    )
    assert rc == 0
    assert (out_dir / "real.txt").exists()
    assert not (out_dir / "fake.txt").exists()


def test_art_generator_cli_flag_variants(tmp_path):
    repo_root = Path(__file__).resolve().parents[1]
    src = tmp_path / "in.png"
    out = tmp_path / "nested" / "out.txt"
    _save_sample_png(src)

    # --input=... form must route to CLI, not GUI
    proc_eq = subprocess.run(
        [
            sys.executable,
            str(repo_root / "art_generator.py"),
            f"--input={src}",
            f"--output={out}",
            "--width",
            "24",
            "--no-face-crop",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_eq.returncode == 0, proc_eq.stderr
    assert out.exists()

    # --width without -i must fail cleanly in CLI rather than opening GUI
    proc_missing_i = subprocess.run(
        [sys.executable, str(repo_root / "art_generator.py"), "--width", "24"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing_i.returncode != 0

    # --version must exit 0 cleanly
    proc_ver = subprocess.run(
        [sys.executable, str(repo_root / "art_generator.py"), "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ver.returncode == 0
    assert "2.0.0" in proc_ver.stdout


def test_cli_web_flag_routing_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    import ascii_studio.web as web_mod

    recorded = {}

    def fake_launch_web(*, host: str, port: int, open_browser: bool) -> None:
        recorded["host"] = host
        recorded["port"] = port
        recorded["open_browser"] = open_browser

    monkeypatch.setattr(web_mod, "launch_web", fake_launch_web)

    rc = cli_main(["--web", "--host", "0.0.0.0", "--port", "9001", "--no-browser"])
    assert rc == 0
    assert recorded == {"host": "0.0.0.0", "port": 9001, "open_browser": False}

    with pytest.raises(SystemExit) as conflict_exc:
        cli_main(["--web", "--cli"])
    assert conflict_exc.value.code != 0

    with pytest.raises(SystemExit) as port_exc:
        cli_main(["--web", "--port", "70000"])
    assert port_exc.value.code != 0


def test_art_generator_web_help_and_gui_default(monkeypatch: pytest.MonkeyPatch) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo_root / "art_generator.py"), "--web", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--web" in proc.stdout
    assert "--host" in proc.stdout
    assert "--port" in proc.stdout
    assert "--no-browser" in proc.stdout

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import art_generator
    import ascii_studio.gui as gui_mod

    gui_calls = []
    monkeypatch.setattr(gui_mod, "launch_gui", lambda: gui_calls.append("gui"))

    for argv in ([], ["--gui"]):
        monkeypatch.setattr(sys, "argv", ["art_generator.py", *argv])
        assert art_generator.main() == 0
    assert gui_calls == ["gui", "gui"]


