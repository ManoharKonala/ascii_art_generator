# 🎨 ASCII Studio (Ultimate ASCII Art Generator v2.0)

Structure-aware ASCII, Unicode Half-Block (`▀`), Braille (`⠀`–`⣿`), and Animated GIF / Video-to-ASCII Studio built in Python with vectorized NumPy rendering, font-measured glyph calibration, and three coexisting frontends: a thread-safe **Tkinter Desktop GUI**, a **FastAPI Web UI**, and a **full-parity CLI**.

![Python](https://img.shields.io/badge/python-v3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Platform](https://img.shields.io/badge/platform-windows%20%7C%20macos%20%7C%20linux-lightgrey.svg)

---

## ✨ Key Capabilities

### 🔬 Structure-Aware Rendering Engine
- **Font-Measured Auto-Calibration:** Measures actual ink coverage and cell aspect ratio (`width / height`) directly from your monospace font using Pillow instead of relying on hardcoded weights.
- **7 Rendering Modes:**
  - `ascii` — Calibrated density mapping with CLAHE, bilateral denoising, unsharp masking, S-curve tone mapping, and optional Canny edge boost.
  - `directional` — Sobel gradient orientation detection that replaces strong edges with directional line glyphs (`|`, `-`, `/`, `\`).
  - `half_block` — Uses `▀` with independent foreground + background colors for **2× vertical resolution** (or `{ ' ', '▀', '▄', '█' }` in monochrome).
  - `braille` — Packs a 2×4 subpixel grid into Unicode Braille (`U+2800`–`U+28FF`) for **8× spatial resolution**.
  - `quadrant` — 2×2 Unicode quadrant block rendering with optimal foreground/background partitioning.
  - `box_edge` — Structure-aware 4-neighbor connected box-drawing and diagonal schematic rendering.
  - `halftone` — Ordered Bayer / dithered geometric dot screen rendering.
- **Floyd–Steinberg Error-Diffusion Dithering:** Smooths gradients on compact block/symbol character sets without harsh contour banding.
- **EXIF Auto-Orientation & Stabilized Face Cropping:** Automatically fixes rotated phone photos (`exif_transpose`) and locks face crop coordinates across animated GIF/video frames.

### 🌈 Color Science & Artistic Styles
- **4 Color Modes:** `none` (monochrome), `true_color` (original photo RGB), `palette` (smooth linear-interpolated or stepped gradients), and `palette_density`.
- **7 Color Palettes:** `grayscale`, `rainbow`, `fire`, `ocean`, `forest`, `sunset`, `neon`.
- **13 Artistic Styles:** `photorealistic`, `sketch`, `painting`, `comic`, `vintage` (true RGB sepia), `cyberpunk`, `minimalist`, `abstract`, `woodcut`, `synthwave`, `watercolor`, `noir`, `thermal`.
- **Tone & Theme Controls:** `invert` (for light backgrounds/printing), `brightness`, `contrast`, `gamma`, and `aspect-ratio` override.

### 🎬 Animated GIF & Video Support
- Decode animated `.gif` files (with proper RGBA frame compositing and per-frame timing) and videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`).
- **Flicker-free Terminal Playback** (`--play`) with ANSI 24-bit TrueColor.
- Export animations to **Animated GIF**, **MP4/AVI Video**, or a **Self-Contained Animated HTML5 Player** (with Play/Pause and speed controls).

### 📤 Consistent Canonical Exporters
Every renderer produces a canonical `ASCIIRenderResult` grid so the GUI preview and all exports match cleanly:
- **Plain Text** (`.txt`)
- **ANSI 24-Bit TrueColor** (`.ans`, run-length optimized)
- **Standalone HTML5** (`.html`, run-merged `<span>` tags + Copy button)
- **Scalable Vector Graphics** (`.svg`, crisp at any zoom)
- **Raster Image** (`.png`, `.jpg`, `.webp` using calibrated glyph bounding boxes and full fg/bg color)

---

## 🚀 Quick Start

### Installation
```bash
git clone https://github.com/yourusername/ascii_art_generator.git
cd ascii_art_generator
pip install -r requirements.txt

# Optional: install as editable package with `ascii-studio` CLI command + dev tools
pip install -e ".[dev]"
```

### Launch the Studio GUI (Tkinter)
```bash
python art_generator.py
# or explicitly:
python art_generator.py --gui
```
- **Debounced, thread-safe live preview** with background cancellation.
- **Side-by-side source preview** (with detected face-crop bounding box).
- **One-click presets**, **custom charset input**, **preview zoom**, **copy to clipboard**, and **JSON preset save/load**.

### Launch the Web UI (FastAPI + Browser Studio)
```bash
# Via the root launcher:
python art_generator.py --web

# Via the installed console scripts or module:
ascii-studio-web
ascii-studio --web --host 127.0.0.1 --port 8000 --no-browser
python -m ascii_studio.web --host 0.0.0.0 --port 8080
```
- **Self-contained browser SPA (`GET /`)**: zero external CDN dependencies, drag-and-drop upload for images/GIFs/videos, built-in sample previews, dynamic preset/mode/style/palette controls, live debounced rendering, light/dark theme sync, source preview with face-crop overlay, animation player, JSON config save/load, and one-click exports.
- **REST API Endpoints**:
  - `GET /api/health` — service health check
  - `GET /api/metadata` — live render modes, styles, color modes, palettes, charsets, presets, samples, and defaults
  - `GET /api/sample/{name}` — PNG preview of built-in synthetic sample images
  - `POST /api/render` — render uploaded image/GIF/video or built-in sample to ASCII text + HTML fragment (+ animation frames)
  - `POST /api/export` — download static (`txt`, `ansi`, `html`, `svg`, `png`, `jpg`, `webp`) or animated (`gif`, `html-anim`, `mp4`, `avi`) exports

---

## 💻 CLI Usage Examples

Run via `python art_generator.py --cli ...` (or `ascii-studio ...` if installed with `pip install -e .`):

```bash
# List curated presets
python art_generator.py --list-presets

# Sharp directional portrait
python art_generator.py --cli -i portrait.jpg -o portrait.txt --preset portrait --width 140

# True-color half-block terminal render auto-fitted to terminal width
python art_generator.py --cli -i photo.jpg --mode half_block --color --fit-terminal

# High-resolution dithered Braille exported as scalable SVG
python art_generator.py --cli -i landscape.jpg -o landscape.svg --mode braille --dither --color

# Cyberpunk neon standalone HTML
python art_generator.py --cli -i city.jpg -o city.html --preset cyberpunk_neon

# Light-theme / printable inverted sketch
python art_generator.py --cli -i photo.jpg -o sketch.png --preset light_print

# Animated GIF / MP4 video -> play in terminal & export animated GIF + HTML player
python art_generator.py --cli -i clip.mp4 --mode half_block --color --fps 12 --max-frames 90 --play -o ascii_clip.gif
python art_generator.py --cli -i anim.gif --mode ascii --color --palette neon -o anim_player.html

# Batch convert an entire folder to PNGs
python art_generator.py --cli --batch -i ./photos -o ./ascii_out --format png --preset terminal_halfblock
```

---

## 🏗️ Project Architecture

```text
ascii_art_generator/
├── art_generator.py            # Backwards-compatible GUI/CLI entry point & facade
├── pyproject.toml              # Package metadata, scripts, pytest & ruff config
├── requirements.txt
├── LICENSE                     # MIT License
├── src/ascii_studio/
│   ├── config.py               # RenderConfig, PRESETS, palettes, ASCIIRenderResult
│   ├── calibration.py          # Pillow glyph ink measurement & 256-entry LUT builder
│   ├── pipeline.py             # EXIF, BT.709 luminance, styles, CLAHE, Sobel, dithering
│   ├── renderers.py            # Vectorized ascii, directional, half_block, braille, quadrant, box_edge, halftone engines
│   ├── exporters.py            # TXT, ANSI 24-bit, run-merged HTML, SVG, PNG/JPEG/WEBP
│   ├── media.py                # GIF/video decoding, terminal playback, GIF/MP4/HTML export
│   ├── cli.py                  # Full-parity & batch CLI (+ --web routing)
│   ├── gui.py                  # Debounced, thread-safe Tkinter Studio UI
│   └── web.py                  # FastAPI REST API + self-contained Web Studio SPA
├── benchmarks/                 # Reproducible performance benchmark suite
└── tests/                      # Unit, GUI, CLI, Web UI, and E2E tests (pytest)
```

---

## 🧪 Development & Testing

```bash
pytest -v
ruff check src tests benchmarks art_generator.py
python benchmarks/run_benchmarks.py --quick
```

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE).
